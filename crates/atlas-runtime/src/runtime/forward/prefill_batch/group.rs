//! The experts of paused prompt positions, run together before the pass walks
//! the positions on.

use super::*;
use crate::runtime::expert_execution::GroupedRow;

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Whether a chunk of `rows` positions starts out with grouped experts:
    /// it is long enough and they have a grouped form that fits the store.
    pub(super) fn groups_experts_of(&self, rows: usize) -> bool {
        let mut operations = self.plan.operations().iter();
        let routed = operations.position(|operation| operation.expert_execution().is_some());
        rows >= self.grouped_prompt_rows
            && routed.is_some_and(|routed| self.grouped_slice_rows(routed, rows) >= 2)
    }

    /// Bytes of one grouped expert output, zero if experts run row by row.
    pub(super) fn grouped_output_bytes(&self) -> u64 {
        let mut operations = self.plan.operations().iter();
        let plan = operations.find_map(|operation| operation.expert_execution());
        plan.map_or(0, |plan| plan.hidden_size().saturating_mul(4))
    }

    /// Runs the experts of every paused lane of a grouped chunk, if the
    /// activation store has room for at least two rows in one slice. Otherwise
    /// each lane runs its own when it walks on. An error carries its position.
    pub(super) fn run_paused_experts(
        &mut self,
        lanes: &mut [Lane],
    ) -> Result<(), (u64, RuntimeError)> {
        let mut paused = lanes
            .iter()
            .filter(|lane| lane.cursor.grouped && lane.cursor.paused());
        let (position, router) = match paused.next() {
            Some(lane) => (lane.position, lane.cursor.index),
            None => return Ok(()),
        };
        let mut count = 1;
        for lane in paused {
            if lane.cursor.index != router {
                return Err((lane.position, RuntimeError::ForwardContract));
            }
            count += 1;
        }
        let routed = match router.checked_add(1) {
            Some(value) => value,
            None => return Err((position, RuntimeError::ForwardContract)),
        };
        let slice_rows = self.grouped_slice_rows(routed, count);
        if slice_rows < 2 {
            return Ok(());
        }
        let mut rows = Vec::with_capacity(count);
        let mut waiting = Vec::with_capacity(count);
        for lane in lanes {
            let Lane {
                position,
                token,
                cursor,
                ..
            } = lane;
            match std::mem::replace(&mut cursor.mode, CursorMode::Decide) {
                CursorMode::Paused { decision, input } => {
                    let replay = cursor.decision;
                    cursor.decision = replay.map(|next| next.saturating_add(1));
                    rows.push(GroupedRow {
                        token,
                        input,
                        decision,
                        replay,
                    });
                    waiting.push((*position, cursor));
                }
                other => cursor.mode = other,
            }
        }
        match self.execute_grouped_experts((router, routed), &mut rows, slice_rows) {
            Ok(outputs) => {
                for ((_, cursor), output) in waiting.into_iter().zip(outputs) {
                    cursor.mode = CursorMode::Executed(output);
                }
                Ok(())
            }
            Err((row, error)) => {
                let failed = waiting.get(row).map_or(position, |(position, _)| *position);
                Err((failed, error))
            }
        }
    }

    /// The finished expert output of a lane, as its own expert stage reports it.
    pub(super) fn grouped_outcome(
        &self,
        routed: usize,
        output: ActivationId,
    ) -> Result<Option<SchedulerActionOutcome>, RuntimeError> {
        let operation = self.plan.operations().get(routed);
        match operation.and_then(|operation| operation.expert_execution()) {
            Some(plan) => Ok(Some(SchedulerActionOutcome::Executed {
                operation_index: routed,
                activation: output,
                logical_dtype: StoredDType::F32,
                shape: [1, plan.hidden_size()],
                byte_len: plan.hidden_size() * 4,
            })),
            None => Err(RuntimeError::ForwardContract),
        }
    }

    /// Releases what a lane still holds, its unclaimed expert output included.
    pub(super) fn drain_lane(
        &mut self,
        lane: &mut Lane,
        primary: Option<RuntimeError>,
    ) -> Option<RuntimeError> {
        let mut unclaimed = [None; 4];
        if let CursorMode::Executed(output) = lane.cursor.mode {
            lane.cursor.mode = CursorMode::Decide;
            unclaimed[0] = Some(output);
        }
        let primary = self.drain_forward_slots(&mut unclaimed, primary, &mut lane.token);
        self.drain_forward_slots(&mut lane.slots, primary, &mut lane.token)
    }
}
