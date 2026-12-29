use std::sync::Arc;

use atlas_backend::ModelBackend;
use atlas_core::{AttentionPlan, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, step};
use super::state::{LayerState, Qwen4State, Scratch};
use crate::{Runtime, RuntimeError};

pub(super) fn need<T>(value: Option<T>) -> Result<T, RuntimeError> {
    match value {
        Some(value) => Ok(value),
        None => Err(RuntimeError::ForwardContract),
    }
}

fn le_i64(bytes: &[u8]) -> Vec<i64> {
    let (chunks, _) = bytes.as_chunks::<8>();
    chunks
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect()
}

impl<B: ModelBackend> Runtime<B> {
    /// Zero-filled per-sequence state of the plan for up to `context_capacity`
    /// tokens. Allocates device memory (recurrent states, KV caches, n-gram
    /// histories) and reads the n-gram hash tables from the checkpoint.
    pub fn new_qwen4_state(
        &mut self,
        context_capacity: u64,
    ) -> Result<Qwen4State<B::Allocation>, RuntimeError> {
        if context_capacity == 0 {
            return Err(RuntimeError::ForwardContract);
        }
        let mut state = Qwen4State {
            capacity: context_capacity,
            position: 0,
            draft_position: self.draft.as_ref().map(|_| 0),
            layers: Vec::new(),
            scratch: Scratch::shared_by(1, context_capacity),
        };
        match self.fill_qwen4_state(&mut state) {
            Ok(()) => Ok(state),
            Err(error) => {
                // The primary error is the one reported; a release failure
                // here still falls back to the allocation's own drop.
                let _ = self.release_qwen4_state(state);
                Err(error)
            }
        }
    }

    fn fill_qwen4_state(
        &mut self,
        state: &mut Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let context_capacity = state.capacity;
        let precision = self.plan.activation_precision();
        let plan = Arc::clone(&self.plan);
        let operations = match self.draft {
            Some(_) => plan.walk_operations(),
            None => plan.operations(),
        };
        for (index, operation) in operations.iter().enumerate() {
            let tables = match operation.ngram_embedding() {
                Some(_) => {
                    let group = need(operation.required_weight_groups().next())?;
                    Some((
                        self.read_ngram_buffer(group, TensorRole::NgramMultipliers)?,
                        self.read_ngram_buffer(group, TensorRole::NgramHeadVocabularySizes)?,
                        self.read_ngram_buffer(group, TensorRole::NgramHeadOffsets)?,
                    ))
                }
                None => None,
            };
            let mut kernels = Kernels::<B> {
                plan: &self.plan,
                store: &self.weights.device_store,
                memory: &mut self.device_memory,
                pool: &mut state.scratch,
                op: index,
                precision,
                prompt_chunk: self.prompt_chunk,
            };
            let layer = if let Some(plan) = operation.token_mix() {
                let conv = step!(kernels.zeros(Site::Attention, plan.conv_history_elements() * 4));
                let recurrent = match kernels.zeros(Site::Attention, plan.state_elements() * 4) {
                    Ok(value) => value,
                    Err(error) => {
                        kernels.put(conv);
                        return Err(error);
                    }
                };
                LayerState::TokenMix { conv, recurrent }
            } else if let Some(AttentionPlan::Grouped(plan)) = operation.attention() {
                let bytes = need(
                    plan.cache_row_bytes(precision)
                        .and_then(|row| row.checked_mul(context_capacity)),
                )?;
                let keys = step!(kernels.zeros(Site::Attention, bytes));
                let mut held = vec![keys];
                let sizes = match plan.indexer() {
                    Some(indexer) => {
                        need(indexer.state_bytes(context_capacity, precision))?.to_vec()
                    }
                    None => Vec::new(),
                };
                // The values, then the indexer's pieces.
                for length in std::iter::once(bytes).chain(sizes) {
                    match kernels.zeros(Site::Attention, length) {
                        Ok(value) => held.push(value),
                        Err(error) => {
                            kernels.recycle(&mut held);
                            return Err(error);
                        }
                    }
                }
                let mut parts = held.into_iter();
                let (keys, values) = (need(parts.next())?, need(parts.next())?);
                LayerState::Attention {
                    keys,
                    values,
                    index: parts.collect(),
                }
            } else if let (Some(plan), Some((multipliers, head_sizes, head_offsets))) =
                (operation.ngram_embedding(), tables)
            {
                LayerState::Ngram {
                    history: step!(kernels.zeros(Site::Stream, plan.conv_history_elements() * 4)),
                    ids: vec![plan.eos_token(); plan.ngram_size() as usize - 1],
                    multipliers,
                    head_sizes,
                    head_offsets,
                }
            } else {
                LayerState::None
            };
            state.layers.push(layer);
        }
        Ok(())
    }

    fn read_ngram_buffer(
        &self,
        group: WeightGroupId,
        role: TensorRole,
    ) -> Result<Vec<i64>, RuntimeError> {
        let plan_group = need(self.plan.weight_group(group))?;
        let tensor = need(plan_group.members().find(|m| m.role() == role))?.tensor();
        let spec = need(self.plan.tensor(tensor))?;
        let bytes = spec.shape().iter().product::<u64>() * 8;
        match self
            .payloads
            .checkpoint
            .read_tensor_range_exact(spec.name(), bytes, 0, bytes)
        {
            Ok(value) => Ok(le_i64(&value)),
            Err(source) => Err(RuntimeError::Checkpoint {
                group,
                tensor,
                source,
            }),
        }
    }

    /// Releases every device allocation of the state. The first release failure
    /// is returned after all releases were attempted.
    pub fn release_qwen4_state(
        &mut self,
        state: Qwen4State<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let mut first = None;
        for mut allocation in state.into_allocations() {
            if let Err(error) = self
                .device_memory
                .release_device_allocation(&mut allocation)
                && first.is_none()
            {
                first = Some(Site::Stream.err(0, error));
            }
        }
        match first {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
