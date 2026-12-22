//! A fixed subset of the vocabulary for the draft head: the chosen rows of
//! the language-model head gathered into one matrix, and the picks mapped back
//! to token ids. Only the draft head reads it; the trunk's head, which checks
//! every drafted token, keeps the full vocabulary.

use std::sync::Arc;

use atlas_backend::{DeviceAllocation, GreedyPick, ModelBackend};
use atlas_core::{OperationKind, StoredDType, TensorId, TensorRole, TokenId, WeightGroupId};

use super::gather::Picked;
use super::kernels::{Kernels, Site, Weight, view};
use super::lifecycle::need;
use super::state::Scratch;
use crate::{DraftVocabularyError, Runtime, RuntimeError};

/// Head rows covered by one checkpoint read at most.
const READ_ROWS: u64 = 4096;

pub(crate) struct DraftVocabulary<A> {
    /// The token of every gathered row, ascending, so that equal maxima
    /// resolve to the lowest token as they do over the full vocabulary.
    tokens: Vec<u64>,
    weights: A,
    /// The F32 per-row scales of an I8 head.
    scales: Option<A>,
    dtype: StoredDType,
    /// Rows, then columns.
    shape: [u64; 2],
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// The draft head's pick over `vocabulary` for every input, with its
    /// softmax probability among the subset's rows.
    pub(super) fn draft_vocabulary_rows(
        &mut self,
        vocabulary: &DraftVocabulary<B::Allocation>,
        inputs: &[&B::Allocation],
        hidden: u64,
    ) -> Result<Picked, RuntimeError> {
        let [rows, columns] = vocabulary.shape;
        if columns != hidden {
            return Err(RuntimeError::ForwardContract);
        }
        let scales = match &vocabulary.scales {
            Some(scales) => Some(view(Site::Linear, self.op, scales)?),
            None => None,
        };
        let weight = Weight {
            view: view(Site::Linear, self.op, &vocabulary.weights)?,
            dtype: vocabulary.dtype,
            shape: &vocabulary.shape,
            scales,
        };
        let outs = self.lin_group_rows(inputs, &[(&weight, rows)], hidden)?;
        let outs = outs.into_iter().flatten().collect();
        let mut tops = self.top_rows_f32(outs, vocabulary.tokens.len())?;
        for top in &mut tops {
            // A non-finite logit is reported as no pick; its row index is not used.
            if let GreedyPick::Token(row) = top.0 {
                let index = usize::try_from(row).map_err(|_| RuntimeError::ForwardContract)?;
                top.0 = GreedyPick::Token(*need(vocabulary.tokens.get(index))?);
            }
        }
        Ok(Picked::Tops(tops))
    }
}

impl<B: ModelBackend> Runtime<B> {
    /// Limits the draft head to `tokens` (any order, repeats ignored), after
    /// `enable_qwen4_draft`. Generated tokens stay those of the full
    /// vocabulary, since the trunk still checks every draft with all of its
    /// logits; a token outside `tokens` is never drafted. A probability the
    /// draft head reports is among `tokens` only, so it is higher than over
    /// the full vocabulary. Returns the device bytes the gathered rows take.
    pub fn limit_qwen4_draft_vocabulary(
        &mut self,
        tokens: &[TokenId],
    ) -> Result<u64, RuntimeError> {
        if self.draft.is_none() {
            return Err(DraftVocabularyError::DraftingNotEnabled.into());
        }
        if self.draft_vocabulary.is_some() {
            return Err(DraftVocabularyError::AlreadySet.into());
        }
        let plan = Arc::clone(&self.plan);
        let head = need(
            plan.draft_operations()
                .iter()
                .find(|operation| operation.kind() == &OperationKind::LanguageModelHead),
        )?;
        let group = need(head.required_weight_groups().next())?;
        let members = need(plan.weight_group(group))?;
        let tensor = need(members.members().find(|m| m.role() == TensorRole::Weight))?.tensor();
        let spec = need(plan.tensor(tensor))?;
        let (vocabulary, columns) = match *spec.shape() {
            [vocabulary, columns] => (vocabulary, columns),
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut chosen: Vec<u64> = tokens.iter().map(|token| token.value()).collect();
        chosen.sort_unstable();
        chosen.dedup();
        match chosen.last() {
            None => return Err(DraftVocabularyError::Empty.into()),
            Some(&token) if token >= vocabulary => {
                return Err(DraftVocabularyError::TokenOutOfRange { token, vocabulary }.into());
            }
            Some(_) => {}
        }
        let dtype = spec.stored_dtype();
        let (element, scale) = match dtype {
            StoredDType::Bf16 => (2, None),
            StoredDType::F32 => (4, None),
            StoredDType::I8 => (1, Some(need(spec.quantization().and_then(|q| q.scale()))?)),
            dtype => return Err(DraftVocabularyError::HeadUnsupported { dtype }.into()),
        };
        let row_bytes = columns
            .checked_mul(element)
            .ok_or(RuntimeError::GroupByteLengthOverflow { group })?;
        let rows = chosen.len() as u64;
        let required = row_bytes
            .checked_add(if scale.is_some() { 4 } else { 0 })
            .and_then(|bytes| bytes.checked_mul(rows))
            .ok_or(RuntimeError::GroupByteLengthOverflow { group })?;
        let available = self.weights.device_store.available_bytes();
        if required > available {
            return Err(RuntimeError::ResidentWeightsDoNotFit {
                required,
                available,
            });
        }
        let weights = self.gather_head_rows(group, tensor, &chosen, vocabulary, row_bytes)?;
        let scales = match scale {
            Some(tensor) => Some(self.gather_head_rows(group, tensor, &chosen, vocabulary, 4)?),
            None => None,
        };
        let mut pool = Scratch::default();
        let mut k = self.qwen4_kernels(&mut pool);
        let weights = k.upload(Site::Linear, &weights)?;
        let scales = match scales {
            Some(scales) => Some(k.upload(Site::Linear, &scales)?),
            None => None,
        };
        let held = weights.byte_len() + scales.as_ref().map_or(0, DeviceAllocation::byte_len);
        self.draft_vocabulary = Some(DraftVocabulary {
            tokens: chosen,
            weights,
            scales,
            dtype,
            shape: [rows, columns],
        });
        Ok(held)
    }

    /// The bytes of rows `chosen` (ascending) of a stored matrix of `rows`
    /// rows, read in spans of at most `READ_ROWS` rows.
    fn gather_head_rows(
        &self,
        group: WeightGroupId,
        tensor: TensorId,
        chosen: &[u64],
        rows: u64,
        row_bytes: u64,
    ) -> Result<Vec<u8>, RuntimeError> {
        let overflow = || RuntimeError::GroupByteLengthOverflow { group };
        let spec = need(self.plan.tensor(tensor))?;
        let total = rows.checked_mul(row_bytes).ok_or_else(overflow)?;
        let width = usize::try_from(row_bytes).map_err(|_| overflow())?;
        let mut gathered = Vec::with_capacity(chosen.len().saturating_mul(width));
        for span in chosen.chunk_by(|a, b| a / READ_ROWS == b / READ_ROWS) {
            let (first, last) = match span {
                [] => continue,
                [only] => (*only, *only),
                [first, .., last] => (*first, *last),
            };
            let bytes = self
                .payloads
                .checkpoint
                .read_tensor_range_exact(
                    spec.name(),
                    total,
                    first * row_bytes,
                    (last - first + 1) * row_bytes,
                )
                .map_err(|source| RuntimeError::Checkpoint {
                    group,
                    tensor,
                    source,
                })?;
            for row in span {
                let start = usize::try_from(row - first).map_err(|_| overflow())? * width;
                gathered.extend_from_slice(need(bytes.get(start..start + width))?);
            }
        }
        Ok(gathered)
    }
}
