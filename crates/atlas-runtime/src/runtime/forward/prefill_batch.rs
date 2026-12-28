//! Prompt positions walked layer by layer.
//!
//! Each position runs its own forward with its own slots and kernels, exactly
//! as alone; only the order of the walks changes. Every position walks to its
//! next routed operation, decides its selection there and starts reading the
//! groups no tier holds, then pauses. The next pass resolves and runs those
//! experts and walks on to the following routed operation. Positions run in
//! order within a pass, so each attention operation still sees every earlier
//! position's rows of its layer, while the reads of later positions overlap
//! the work of earlier ones. The experts of paused positions are kept in their
//! tiers as far as possible, and finished reads move into the host store after
//! every position, so that waiting reads get their room.
//!
//! In a chunk of enough positions (`GROUPED_PROMPT_ROWS`), the pass first runs
//! the experts of all paused positions together, each expert once over all
//! positions that chose it (`group`).

use super::*;
use crate::runtime::routing_execution::RoutingStage;
use crate::{GenerationControl, GenerationObserver, GenerationRequest};
use atlas_core::RoutingDecision;

mod group;

/// Prompt positions walked together unless the runtime is told otherwise.
///
/// Every expert is read once per walk, so a longer walk reads less from the
/// drive. With DeepSeek V4.1 Flash, the first token of a 1,209-token prompt
/// takes 103 s instead of the 171 s of walks of 64, for 0.28 GB more host
/// memory (48 GiB host store, 2.5 GiB VRAM margin set by hand).
pub(in crate::runtime) const PREFILL_LANES: usize = 512;

/// Rows of a chunk from which its experts run once for all rows instead of row
/// by row. The last, short chunk of a long prompt counts by its own rows.
///
/// DeepSeek V4.1 Flash, 48 GiB host store, rows together against one by one:
/// the first token of prompts of 521 and 267 tokens comes 26 % and 9 % earlier,
/// that of 153 and 134 tokens 6 % later. 266 rows, the 267-token prompt without
/// its last token, are the smallest measured number that gains. Why fewer rows
/// are faster one by one is not measured.
pub(in crate::runtime) const GROUPED_PROMPT_ROWS: usize = 266;

/// Where a walk of the plan resumes, and what it does at a routed operation.
pub(super) struct PlanCursor {
    pub(super) index: usize,
    mode: CursorMode,
    /// The decision the next resolution's uses are replayed at: the one it
    /// would have had with positions run one after another.
    decision: Option<u64>,
    /// The experts of this chunk run once for all its rows.
    grouped: bool,
}

enum CursorMode {
    /// Route, resolve and run the experts in one step.
    Whole,
    /// Pause after deciding the selection.
    Decide,
    /// Paused at `index` with this selection decided for `input`.
    Paused {
        decision: RoutingDecision,
        input: ActivationId,
    },
    /// Paused at `index`; its experts have run and their output waits here.
    Executed(ActivationId),
}

impl PlanCursor {
    const fn paused(&self) -> bool {
        matches!(self.mode, CursorMode::Paused { .. })
    }
}

/// What one call of [`Runtime::prefill_lanes`] did.
pub(super) struct PrefilledLanes {
    /// Leading positions whose rows every layer holds.
    pub(super) walked: usize,
    /// The observer stopped the run. Without a `walked` position, early layers
    /// may hold rows of these positions that later layers lack.
    pub(super) stopped: bool,
}

struct Lane {
    position: u64,
    execution: ExecutionContext,
    token: TokenExecution,
    slots: [Option<ActivationId>; 4],
    cursor: PlanCursor,
    done: bool,
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub(super) fn run_forward_plan(
        &mut self,
        execution: ExecutionContext,
        token: &mut TokenExecution,
        slots: &mut [Option<ActivationId>; 4],
        caches: Option<&[LayerCaches]>,
        prefill: bool,
    ) -> Result<Option<(ActivationId, TokenId)>, RuntimeError> {
        let mut cursor = PlanCursor {
            index: 0,
            mode: CursorMode::Whole,
            decision: None,
            grouped: false,
        };
        self.walk_forward_plan((execution, token), slots, caches, prefill, &mut cursor)
    }

    /// One routed operation under `cursor`: `Ok(None)` when the walk pauses.
    pub(super) fn routed_step(
        &mut self,
        token: &mut TokenExecution,
        cursor: &mut PlanCursor,
        router: usize,
        routed: usize,
        input: ActivationId,
    ) -> Result<Option<SchedulerActionOutcome>, RuntimeError> {
        let stage = match std::mem::replace(&mut cursor.mode, CursorMode::Decide) {
            CursorMode::Whole => {
                cursor.mode = CursorMode::Whole;
                RoutingStage::Whole
            }
            CursorMode::Paused { decision, .. } => RoutingStage::Resolve(decision),
            CursorMode::Executed(output) => return self.grouped_outcome(routed, output),
            CursorMode::Decide => {
                let decision =
                    match token.route_stage(self, (router, routed), input, RoutingStage::Decide) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    };
                let absent: Vec<WeightGroupId> = decision
                    .selections()
                    .map(|selection| selection.group())
                    .filter(|group| self.weights.device_store.group(*group).is_none())
                    .collect();
                self.weights
                    .keep_for_row(decision.selections().map(|selection| selection.group()));
                self.prefetch_group_payloads(&absent);
                // Rows by themselves need their experts row by row, in the
                // order the reads were queued.
                if cursor.grouped {
                    self.order_waiting_reads(routed);
                }
                cursor.index = router;
                cursor.mode = CursorMode::Paused { decision, input };
                return Ok(None);
            }
        };
        let ran: Vec<WeightGroupId> = match &stage {
            RoutingStage::Resolve(decision) => decision
                .selections()
                .map(|selection| selection.group())
                .collect(),
            RoutingStage::Whole | RoutingStage::Decide => Vec::new(),
        };
        self.weights.set_decision_time(cursor.decision);
        cursor.decision = cursor.decision.map(|next| next.saturating_add(1));
        let resolved = token.route_and_execute_stage(self, (router, routed), input, stage);
        self.weights.set_decision_time(None);
        self.weights.release_kept(ran);
        match resolved {
            Ok((_, outcome)) => Ok(Some(outcome)),
            Err(error) => Err(error),
        }
    }

    /// Sets how many prompt positions are walked together, at least one. It
    /// changes the order of the work, not the results: an expert that several
    /// of them select is read once for all of them.
    #[must_use]
    pub fn with_prompt_lanes(mut self, lanes: usize) -> Self {
        self.prompt_lanes = lanes.max(1);
        self
    }

    /// Sets from how many rows a prompt chunk runs each expert once for all
    /// rows that chose it, at least two. It changes the speed, not the results.
    #[must_use]
    pub fn with_grouped_prompt_rows(mut self, rows: usize) -> Self {
        self.grouped_prompt_rows = rows.max(2);
        self
    }

    /// Prefills a leading run of `positions` (position, token) walked
    /// together. Positions join while the activations paused positions hold,
    /// with the expert output each gets before a grouped chunk walks on, stay
    /// within half the free activation capacity, so one walking position keeps
    /// the other half. `observer` may stop the walk after every pass;
    /// what the positions hold is then released behind the closing barrier,
    /// as after a complete walk. An error carries the failing position.
    pub(super) fn prefill_lanes(
        &mut self,
        request: &GenerationRequest,
        caches: &[LayerCaches],
        positions: &[(u64, TokenId)],
        observer: &mut dyn GenerationObserver,
    ) -> Result<PrefilledLanes, (u64, RuntimeError)> {
        let start = self.weights.decision_clock().saturating_add(1);
        let per_position = self.prefill_decisions();
        let grouped = self.groups_experts_of(positions.len());
        let mut lanes: Vec<Lane> = positions
            .iter()
            .zip(0_u64..)
            .map(|(&(position, token), lane)| {
                let execution =
                    ExecutionContext::new(request.trace(), token, TokenPosition::new(position));
                Lane {
                    position,
                    execution,
                    token: TokenExecution::new(execution),
                    slots: [None; 4],
                    cursor: PlanCursor {
                        index: 0,
                        mode: CursorMode::Decide,
                        decision: Some(start.saturating_add(lane.saturating_mul(per_position))),
                        grouped,
                    },
                    done: false,
                }
            })
            .collect();
        let first = positions.first().map_or(0, |&(position, _)| position);
        if let Err(error) = self.start_engram_reads(positions) {
            return Err((first, error));
        }
        self.open_token_deferral();
        self.payloads.retain_prefetch(true);
        self.weights.defer_use_times(true);
        let mut failure = self
            .flush_before_staging(0)
            .err()
            .map(|error| (first, error));
        let base = self.activation_store.resident_bytes();
        let room = (self.activation_store.available_bytes())
            .saturating_add(self.activation_store.retiring_bytes())
            / 2;
        let output = match grouped {
            true => self.grouped_output_bytes(),
            false => 0,
        };
        let mut joined = 0;
        let mut joining = true;
        let mut stopped = false;
        while failure.is_none() && lanes.iter().take(joined.max(1)).any(|lane| !lane.done) {
            if let Err(error) = self.run_paused_experts(&mut lanes) {
                failure = Some(error);
                break;
            }
            #[cfg(test)]
            if (lanes.iter()).any(|lane| matches!(lane.cursor.mode, CursorMode::Executed(_))) {
                let held = self.activation_store.resident_bytes().saturating_sub(base);
                self.stage_sync.grouped_over_half |= held > room;
            }
            for (index, lane) in lanes.iter_mut().enumerate() {
                if joining && index >= joined {
                    let held = self.activation_store.resident_bytes().saturating_sub(base);
                    let each = held / u64::try_from(joined.max(1)).unwrap_or(u64::MAX);
                    let outputs = output.saturating_mul(index as u64 + 1);
                    let wanted = held.saturating_add(each).saturating_add(outputs);
                    if index > 0 && wanted > room {
                        break;
                    }
                    joined = index + 1;
                }
                if index >= joined || lane.done {
                    continue;
                }
                let walked = match self.walk_lane(lane, caches) {
                    Ok(()) => self.admit_for_lane(lane),
                    Err(error) => Err(error),
                };
                if let Err(error) = walked {
                    failure = Some((lane.position, error));
                    break;
                }
            }
            if joining && joined < self.grouped_prompt_rows {
                for lane in &mut lanes {
                    lane.cursor.grouped = false;
                }
            }
            joining = false;
            if failure.is_none() && observer.prompt_layer() == GenerationControl::Stop {
                stopped = true;
                break;
            }
        }
        let walked = match lanes.iter().take(joined).all(|lane| lane.done) {
            true => joined,
            false => 0,
        };
        self.payloads.retain_prefetch(false);
        self.weights.clear_kept();
        self.weights.defer_use_times(false);
        if joined < positions.len() && !stopped {
            tracing::debug!(
                joined,
                asked = positions.len(),
                "the activation store shortened a prompt chunk"
            );
        }
        if stopped {
            let mut drained = None;
            for lane in &mut lanes {
                drained = self.drain_lane(lane, drained);
            }
            failure = drained
                .or(self.release_engram_rows().err())
                .map(|error| (first, error));
        }
        let last_operation = self.plan.operations().len().saturating_sub(1);
        let failure = match failure {
            Some((position, primary)) => {
                let mut primary = Some(primary);
                for lane in &mut lanes {
                    primary = self.drain_lane(lane, primary);
                }
                let primary = primary.unwrap_or(RuntimeError::ForwardContract);
                Some((position, self.release_engram_rows_after(primary)))
            }
            None => None,
        };
        let flushed = if self.token_deferral_open() {
            let flushed = self.flush_into_token(last_operation);
            let _ = self.close_token_deferral();
            flushed
        } else {
            Ok(())
        };
        for lane in lanes {
            let _ = lane.token.finish();
        }
        match (failure, flushed) {
            (None, Ok(())) => Ok(PrefilledLanes { walked, stopped }),
            (None, Err(error)) => Err((first, error)),
            (Some(failure), Ok(())) => Err(failure),
            (Some(failure), Err(error)) => {
                tracing::error!(error = %error, "deferred barrier failed after a prefill failure");
                Err(failure)
            }
        }
    }

    /// Routed operations one prompt position resolves: those before the end
    /// of its walk after the last attention operation.
    fn prefill_decisions(&self) -> u64 {
        let operations = self.plan.operations();
        let stop = operations
            .iter()
            .rposition(|operation| matches!(operation.kind(), OperationKind::Attention { .. }))
            .unwrap_or(0);
        let routed = operations
            .iter()
            .take(stop)
            .filter(|operation| matches!(operation.kind(), OperationKind::Routing { .. }))
            .count();
        u64::try_from(routed).unwrap_or(u64::MAX)
    }

    /// Loads finished reads into the host store, on the account of `lane`.
    fn admit_for_lane(&mut self, lane: &mut Lane) -> Result<(), RuntimeError> {
        let mut measurements = PreparationMeasurements::default();
        let admitted =
            self.admit_arrived_reads(lane.cursor.index, lane.execution, &mut measurements);
        lane.token.record_preparation(measurements);
        admitted
    }

    fn walk_lane(&mut self, lane: &mut Lane, caches: &[LayerCaches]) -> Result<(), RuntimeError> {
        let walked = self.walk_forward_plan(
            (lane.execution, &mut lane.token),
            &mut lane.slots,
            Some(caches),
            true,
            &mut lane.cursor,
        );
        match walked {
            Ok(None) => {
                lane.done = !lane.cursor.paused();
                Ok(())
            }
            Ok(Some((logits, _))) => {
                lane.done = true;
                self.evict_activation(logits).map(|_| ())
            }
            Err(error) => Err(error),
        }
    }
}
