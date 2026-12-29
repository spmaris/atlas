//! The multi-token-prediction draft head: its weights made resident, the
//! trunk streams it reads kept per row, and its walk over the draft segment.

use std::sync::Arc;
use std::time::Instant;

use atlas_backend::{DeviceAllocation, ModelBackend};
use atlas_core::{
    ExecutionContext, ExecutionTraceId, OperationKind, StoredDType, TensorRole, TokenId,
    TokenPosition, WeightGroupId,
};

use super::draft_input::DraftNorms;
use super::gather::{Pick, Picked};
use super::kernels::{Kernels, Site};
use super::lifecycle::need;
use super::row::{Lane, Row};
use super::state::{Qwen4State, Scratch};
use super::streams::{Qwen4Streams, StreamWants, picked_tokens};
use crate::runtime::required_preload::PreloadItem;
use crate::{
    HostAttentionError, RequiredPreloadSummary, Runtime, RuntimeError, TierState, TokenExecution,
};

/// One row's trunk streams entering the trunk's final stream collapse (every
/// stream's F32 values in turn), on the device. Consumed by a draft call, or
/// handed back with `recycle_hidden`.
pub struct Qwen4Hidden<A> {
    pub(super) streams: A,
}

impl<A: DeviceAllocation> Qwen4State<A> {
    /// Returns a kept row the draft head will not read to the state's pool.
    pub fn recycle_hidden(&mut self, hidden: Qwen4Hidden<A>) {
        self.scratch.put(hidden.streams);
    }
}

impl<A: DeviceAllocation> Qwen4Streams<A> {
    /// Returns a kept row the draft head will not read to the shared pool.
    pub fn recycle_hidden(&mut self, hidden: Qwen4Hidden<A>) {
        self.scratch.put(hidden.streams);
    }
}

/// The top token of `logits` and its softmax probability in F32, the first
/// index winning a tie; `None` for empty or non-finite logits.
#[must_use]
pub fn draft_top1(logits: &[f32]) -> Option<(TokenId, f32)> {
    let (index, &top) = logits
        .iter()
        .enumerate()
        .try_fold(None::<(usize, &f32)>, |best, (index, value)| {
            if !value.is_finite() {
                return Err(());
            }
            Ok(match best {
                Some((_, best_value)) if *best_value >= *value => best,
                _ => Some((index, value)),
            })
        })
        .ok()??;
    let sum: f32 = logits.iter().map(|value| (value - top).exp()).sum();
    let token = u64::try_from(index).ok()?;
    Some((TokenId::new(token), 1.0 / sum))
}

/// The greedy picks after each row and each row's kept streams.
pub type KeptPicks<A> = (Vec<TokenId>, Vec<Qwen4Hidden<A>>);

pub(super) fn hidden_rows<A>(kept: Vec<A>) -> Vec<Qwen4Hidden<A>> {
    kept.into_iter()
        .map(|streams| Qwen4Hidden { streams })
        .collect()
}

impl<B: ModelBackend> Runtime<B> {
    /// Whether `enable_qwen4_draft` has run.
    #[must_use]
    pub const fn qwen4_draft_enabled(&self) -> bool {
        self.draft.is_some()
    }

    /// Makes the draft head's weights device resident and its input norms
    /// ready. States made afterwards carry the draft layer and a draft
    /// position; states made before cannot run the draft head. Refuses a plan
    /// without a draft segment, and with `ResidentWeightsDoNotFit` when the
    /// device store cannot hold the head's weights.
    pub fn enable_qwen4_draft(&mut self) -> Result<RequiredPreloadSummary, RuntimeError> {
        let started = Instant::now();
        if self.draft.is_some() {
            return Err(RuntimeError::ForwardContract);
        }
        if self.host_attention_layers > 0 {
            let layers = self.host_attention_layers;
            return Err(HostAttentionError::DraftHead { layers }.into());
        }
        let plan = Arc::clone(&self.plan);
        let input = need(
            plan.draft_operations()
                .first()
                .filter(|operation| operation.kind() == &OperationKind::DraftInput),
        )?;
        let group = need(input.required_weight_groups().next())?;
        let epsilon = need(
            plan.draft_operations()
                .iter()
                .find_map(|operation| operation.low_rank_hyper_connection()),
        )?
        .norm_eps();
        let embedding = self.read_draft_norm(group, TensorRole::DraftEmbeddingNormalization)?;
        let hidden = self.read_draft_norm(group, TensorRole::DraftHiddenNormalization)?;
        let trunk = plan.operations().len();
        let mut items = Vec::new();
        let mut required = 0_u64;
        for (offset, operation) in plan.draft_operations().iter().enumerate() {
            let routed = operation
                .routed_weight_groups()
                .into_iter()
                .flat_map(|routed| routed.candidates());
            for group in operation.required_weight_groups().chain(routed) {
                if !plan.is_draft_group(group)
                    || items.iter().any(|item: &PreloadItem| item.group == group)
                {
                    continue;
                }
                let Some(state) = self.weights.residency.state(group) else {
                    return Err(RuntimeError::UnknownWeightGroup { group });
                };
                if state.device() == TierState::Resident {
                    continue;
                }
                let bytes = match self.weights.expected_groups.get(&group) {
                    Some(expected) => expected.byte_len,
                    None => return Err(RuntimeError::UnknownWeightGroup { group }),
                };
                required = required
                    .checked_add(bytes)
                    .ok_or(RuntimeError::GroupByteLengthOverflow { group })?;
                items.push(PreloadItem {
                    group,
                    operation_index: trunk + offset,
                    host: state.host() != TierState::Resident,
                    device: true,
                });
            }
        }
        let available = self.weights.device_store.available_bytes();
        if required > available {
            return Err(RuntimeError::ResidentWeightsDoNotFit {
                required,
                available,
            });
        }
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(0),
            TokenId::new(0),
            TokenPosition::new(0),
        );
        let summary = self.load_preload_items(&items, execution, true, started)?;
        // Uploaded once here and kept on the device for every draft call.
        let mut pool = Scratch::default();
        let mut k = self.qwen4_kernels(&mut pool);
        let embedding = k.upload(Site::Stream, &embedding)?;
        let hidden = k.upload(Site::Stream, &hidden)?;
        self.draft = Some(DraftNorms {
            embedding,
            hidden,
            epsilon,
        });
        Ok(summary)
    }

    /// `1 + w` of a draft input norm as F32 bytes.
    fn read_draft_norm(
        &self,
        group: WeightGroupId,
        role: TensorRole,
    ) -> Result<Vec<u8>, RuntimeError> {
        let plan_group = need(self.plan.weight_group(group))?;
        let tensor = need(plan_group.members().find(|m| m.role() == role))?.tensor();
        let spec = need(self.plan.tensor(tensor))?;
        let elements = spec.shape().iter().product::<u64>();
        let element = match spec.stored_dtype() {
            StoredDType::Bf16 => 2,
            StoredDType::F32 => 4,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let bytes = elements * element;
        let raw = self
            .payloads
            .checkpoint
            .read_tensor_range_exact(spec.name(), bytes, 0, bytes)
            .map_err(|source| RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            })?;
        let weights = raw.chunks_exact(element as usize).map(|chunk| match chunk {
            [a, b] => f32::from_bits(u32::from(u16::from_le_bytes([*a, *b])) << 16),
            [a, b, c, d] => f32::from_le_bytes([*a, *b, *c, *d]),
            _ => 0.0,
        });
        Ok(weights.flat_map(|w| (1.0 + w).to_le_bytes()).collect())
    }

    /// The index of the trunk's last stream collapse.
    fn trunk_collapse(&self) -> Result<usize, RuntimeError> {
        self.plan
            .operations()
            .iter()
            .rposition(|operation| operation.kind() == &OperationKind::StreamCollapse)
            .ok_or(RuntimeError::ForwardContract)
    }

    /// `run_qwen4_prompt_chunk` that also keeps every row's trunk streams for
    /// the draft head: the walk runs on through the trunk's stream collapse.
    /// The state's later results are the same as without keeping.
    pub fn run_qwen4_prompt_chunk_kept(
        &mut self,
        tokens: &[TokenId],
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Vec<Qwen4Hidden<B::Allocation>>, RuntimeError> {
        let stop = Some(self.trunk_collapse()? + 1);
        let token = *need(tokens.first())?;
        let position = TokenPosition::new(state.position);
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), token, position);
        let mut measured = TokenExecution::new(execution);
        let (_, kept) = self.with_prompt_arithmetic(|runtime| {
            runtime.qwen4_walk_kept(
                tokens,
                position,
                state,
                &mut measured,
                (stop, Pick::Logits, true),
                None,
            )
        })?;
        if kept.len() != tokens.len() {
            for streams in kept {
                state.scratch.put(streams);
            }
            return Err(RuntimeError::ForwardContract);
        }
        Ok(hidden_rows(kept))
    }

    /// Consecutive tokens at the state's next positions in one walk, as
    /// `run_qwen4_stream_greedy_rows`: the token `select_next_token` picks after
    /// each row, and each row's trunk streams for the draft head.
    pub fn run_qwen4_greedy_rows_kept(
        &mut self,
        tokens: &[TokenId],
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<KeptPicks<B::Allocation>, RuntimeError> {
        let first = *need(tokens.first())?;
        let position = TokenPosition::new(state.position);
        let execution = ExecutionContext::new(ExecutionTraceId::new(0), first, position);
        let mut measured = TokenExecution::new(execution);
        let (picked, kept) = self.qwen4_walk_kept(
            tokens,
            position,
            state,
            &mut measured,
            (None, Pick::Greedy, true),
            None,
        )?;
        let picks = picked_tokens(picked);
        match picks {
            Ok(picks) if picks.len() == tokens.len() && kept.len() == tokens.len() => {
                Ok((picks, hidden_rows(kept)))
            }
            other => {
                for streams in kept {
                    state.scratch.put(streams);
                }
                Err(other.err().unwrap_or(RuntimeError::ForwardContract))
            }
        }
    }

    /// Runs the draft head over `rows` at the state's draft position, each a
    /// row's kept trunk streams with the token that follows that row, and
    /// returns the head's logits after the last row. The rows are consumed;
    /// several rows in one call give the same logits and state as one call
    /// per row. The draft position advances by the row count on success;
    /// after an error the state must be discarded.
    pub fn run_qwen4_draft_rows(
        &mut self,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut walked = Vec::with_capacity(rows.len());
        let at = state.draft_position.unwrap_or(0);
        for (offset, (hidden, token)) in (at..).zip(rows) {
            let mut row = Row::new(token, offset, 0);
            row.kept = Some(hidden.streams);
            row.wants = StreamWants::Nothing;
            walked.push(row);
        }
        let result = self.qwen4_draft_walk(&mut walked, state, Pick::Logits);
        for row in walked {
            row.release_into(&mut state.scratch);
        }
        match result? {
            Picked::Logits(mut logits) => logits.pop().filter(|row| !row.is_empty()),
            Picked::Picks(_) | Picked::Tops(_) | Picked::Each(_) => None,
        }
        .ok_or(RuntimeError::ForwardContract)
    }

    pub(super) fn qwen4_draft_walk(
        &mut self,
        rows: &mut [Row<B::Allocation>],
        state: &mut Qwen4State<B::Allocation>,
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        self.check_qwen4_layers(state)?;
        let at = state.draft_position.ok_or(RuntimeError::ForwardContract)?;
        let count = u64::try_from(rows.len()).map_err(|_| RuntimeError::ForwardContract)?;
        if self.draft.is_none() || at.checked_add(count).is_none_or(|end| end > state.capacity) {
            return Err(RuntimeError::ForwardContract);
        }
        let first = need(rows.first())?.token;
        let last = need(rows.last_mut())?;
        last.wants = StreamWants::Logits;
        let execution =
            ExecutionContext::new(ExecutionTraceId::new(0), first, TokenPosition::new(at));
        let mut measured = TokenExecution::new(execution);
        let Qwen4State {
            capacity,
            layers,
            scratch,
            ..
        } = &mut *state;
        let mut lanes = [Lane {
            layers,
            capacity: *capacity,
            split: None,
        }];
        let span = self.plan.trunk_len()..self.plan.walk_operations().len();
        let picked =
            self.qwen4_rows_span(rows, &mut lanes, scratch, &mut measured, span, false, pick)?;
        state.draft_position = Some(at + count);
        Ok(picked)
    }

    /// Uploads one row's trunk streams from host F32 values, for a draft head
    /// fed from elsewhere than this state's trunk.
    pub fn upload_qwen4_hidden(
        &mut self,
        values: &[f32],
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Qwen4Hidden<B::Allocation>, RuntimeError> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut k = self.qwen4_kernels(&mut state.scratch);
        let streams = k.upload(Site::Stream, &bytes)?;
        Ok(Qwen4Hidden { streams })
    }

    /// The F32 values of a kept row.
    pub fn read_qwen4_hidden(
        &mut self,
        hidden: &Qwen4Hidden<B::Allocation>,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let count = usize::try_from(hidden.streams.byte_len() / 4)
            .map_err(|_| RuntimeError::ForwardContract)?;
        let mut k = self.qwen4_kernels(&mut state.scratch);
        k.read_f32(&hidden.streams, count)
    }

    pub(super) fn qwen4_kernels<'a>(
        &'a mut self,
        pool: &'a mut Scratch<B::Allocation>,
    ) -> Kernels<'a, B> {
        Kernels {
            plan: &self.plan,
            store: &self.weights.device_store,
            memory: &mut self.device_memory,
            pool,
            op: 0,
            precision: self.plan.activation_precision(),
            prompt_chunk: self.prompt_chunk,
        }
    }

    /// `read_qwen4_stream_prompt` that keeps every prompt row's trunk streams
    /// for the draft head, as `run_qwen4_prompt_chunk_kept`.
    pub fn read_qwen4_stream_prompt_kept(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        tokens: &[TokenId],
    ) -> Result<Vec<Qwen4Hidden<B::Allocation>>, RuntimeError> {
        let chunk = usize::try_from(self.prompt_chunk)
            .unwrap_or(usize::MAX)
            .max(1);
        let mut kept = Vec::with_capacity(tokens.len());
        let result = self.with_stream(streams, slot, |runtime, state| {
            for rows in tokens.chunks(chunk) {
                match runtime.run_qwen4_prompt_chunk_kept(rows, state) {
                    Ok(hidden) => kept.extend(hidden),
                    Err(error) => {
                        for hidden in kept.drain(..) {
                            state.recycle_hidden(hidden);
                        }
                        return Err(error);
                    }
                }
            }
            Ok(())
        });
        result.map(|()| kept)
    }

    /// `run_qwen4_greedy_rows_kept` on sequence `slot`.
    pub fn run_qwen4_stream_greedy_rows_kept(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        tokens: &[TokenId],
    ) -> Result<KeptPicks<B::Allocation>, RuntimeError> {
        self.with_stream(streams, slot, |runtime, state| {
            runtime.run_qwen4_greedy_rows_kept(tokens, state)
        })
    }

    /// `run_qwen4_draft_rows` on sequence `slot`.
    pub fn run_qwen4_stream_draft_rows(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
    ) -> Result<Vec<f32>, RuntimeError> {
        self.with_stream(streams, slot, |runtime, state| {
            runtime.run_qwen4_draft_rows(rows, state)
        })
    }

    /// Runs `body` on sequence `slot` with the streams' shared pool.
    fn with_stream<T>(
        &mut self,
        streams: &mut Qwen4Streams<B::Allocation>,
        slot: usize,
        body: impl FnOnce(&mut Self, &mut Qwen4State<B::Allocation>) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        let state = streams
            .states
            .get_mut(slot)
            .ok_or(RuntimeError::ForwardContract)?;
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        let result = body(self, state);
        std::mem::swap(&mut state.scratch, &mut streams.scratch);
        result
    }
}
