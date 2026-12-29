//! Fast attention with its sums split over parts of the context, and the
//! device scratch it keeps.
//!
//! With `AttentionSums::Split` a token attending 192 keys or more runs here
//! whichever entry it came through, and every other token on the exact kernels. The
//! choice and the split follow from the token's own key count and the model's
//! shape, so its bits do not depend on the tokens it shares a call with.

use super::chunk::SelectionArgument;
use super::rows::AttentionRowArgument;
use super::*;
use atlas_core::AttentionSums;
use std::ops::Range;

/// Part records of one launch of 16 tokens x 16 heads x 64 parts; the native
/// kernel asserts the same figure.
const SPLIT_ATTENTION_SCRATCH_BYTES: u64 = 17_039_360;

/// The scratch of a backend. A failed allocation is remembered: trying again
/// later could change a sequence's bits partway through.
pub(in crate::hip::memory) enum SplitAttentionScratch {
    Unrequested,
    Held(RocmAllocation),
    Unavailable,
}

/// How the rows of a launch relate.
#[derive(Clone, Copy)]
pub(super) enum RowRelation {
    /// Each row has caches of its own.
    Separate,
    /// Consecutive tokens of one cache.
    Sequence,
}

/// The two norm weights with their byte offsets.
#[derive(Clone, Copy)]
pub(super) struct NormPointers {
    pub(super) query: (*const c_void, u64),
    pub(super) key: (*const c_void, u64),
}

// Native contract as in `super::rows`.
unsafe extern "C" {
    fn atlas_hip_split_attention_serves_v1(
        length: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        bf16_rounding: u32,
        keys: *const c_void,
    ) -> u32;
    fn atlas_hip_split_attention_v1(
        rows: *const AttentionRowArgument,
        selections: *const SelectionArgument,
        used: u32,
        sequence: u32,
        ratio: u64,
        norm_query: *const c_void,
        norm_query_offset: u64,
        norm_key: *const c_void,
        norm_key_offset: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        scale: f32,
        max_context: u64,
        dtype: u32,
        bf16_rounding: u32,
        scratch: *mut c_void,
        scratch_bytes: u64,
    ) -> i32;
}

/// Keys a validated row attends: every position up to its own, or the selected
/// groups and the tail.
fn attended(row: &AttentionRowArgument, selection: Option<(&SelectionArgument, u64)>) -> u64 {
    let end = row.position + 1;
    match selection {
        None => end,
        Some((s, ratio)) => s.count * ratio + (end - s.tail_start),
    }
}

/// Contiguous runs of equal values in `served`.
pub(super) fn runs(served: &[bool]) -> Vec<(Range<usize>, bool)> {
    let mut runs: Vec<(Range<usize>, bool)> = Vec::new();
    for (at, &value) in served.iter().enumerate() {
        match runs.last_mut() {
            Some((range, last)) if *last == value => range.end = at + 1,
            _ => runs.push((at..at + 1, value)),
        }
    }
    runs
}

impl AttentionSumsBackend for RocmDeviceMemory {
    fn set_attention_sums(&mut self, sums: AttentionSums) {
        self.attention_sums = sums;
    }

    fn attention_sums(&self) -> AttentionSums {
        self.attention_sums
    }
}

impl RocmDeviceMemory {
    /// Which of these validated rows the split kernels take: none with ordered
    /// sums or without scratch.
    pub(super) fn split_attention_serves(
        &mut self,
        g: &GroupedAttentionGeometry,
        rows: &[AttentionRowArgument],
        selections: Option<(&[SelectionArgument], u64)>,
    ) -> Vec<bool> {
        if self.attention_sums != AttentionSums::Split {
            return vec![false; rows.len()];
        }
        let mut served = Vec::with_capacity(rows.len());
        for (r, row) in rows.iter().enumerate() {
            let selection = match selections {
                Some((lists, ratio)) => lists.get(r).map(|s| (s, ratio)),
                None => None,
            };
            // SAFETY: a pure function of its scalars; the key pointer is only
            // tested for alignment.
            let serves = unsafe {
                atlas_hip_split_attention_serves_v1(
                    attended(row, selection),
                    g.heads(),
                    g.kv_heads(),
                    g.head_dim(),
                    g.rotary_dim(),
                    u32::from(numerical::rounds_to_bf16(g.precision())),
                    row.keys,
                )
            };
            served.push(serves == 1);
        }
        if served.contains(&true) && self.split_attention_scratch().is_none() {
            served.fill(false);
        }
        served
    }

    /// The scratch, allocated on the first use and freed with the backend.
    fn split_attention_scratch(&mut self) -> Option<*mut c_void> {
        self.request_split_attention_scratch(SPLIT_ATTENTION_SCRATCH_BYTES);
        match &self.split_attention_scratch {
            SplitAttentionScratch::Held(RocmAllocation {
                resource: Some(resource),
                ..
            }) => Some(resource.pointer),
            _ => None,
        }
    }

    /// The first request decides for the life of the backend.
    fn request_split_attention_scratch(&mut self, bytes: u64) {
        if matches!(
            self.split_attention_scratch,
            SplitAttentionScratch::Unrequested
        ) {
            self.split_attention_scratch = match self.allocate_device_bytes(bytes) {
                Ok(allocation) => SplitAttentionScratch::Held(allocation),
                Err(error) => {
                    tracing::warn!(%error, "no split attention scratch; computing precisely");
                    SplitAttentionScratch::Unavailable
                }
            };
        }
    }

    /// Makes the first scratch request one no device can hold, for tests of the
    /// fallback that must not fill the device other tests share.
    #[doc(hidden)]
    pub fn exhaust_split_attention_scratch(&mut self) {
        self.request_split_attention_scratch(1 << 50);
    }

    /// Runs rows that `split_attention_serves` accepted. The device must be
    /// bound and every row validated as for the exact entry.
    pub(super) fn split_attention(
        &mut self,
        norms: NormPointers,
        g: &GroupedAttentionGeometry,
        rows: &[AttentionRowArgument],
        selections: Option<(&[SelectionArgument], u64)>,
        relation: RowRelation,
    ) -> Result<(), BackendError> {
        let used = super::rows::count(rows.len(), NumericalPrimitive::GroupedAttention)?;
        let (lists, ratio) = match selections {
            None => (std::ptr::null(), 0),
            Some((lists, ratio)) if lists.len() == rows.len() => (lists.as_ptr(), ratio),
            Some(_) => {
                return Err(BackendError::NumericalGeometry {
                    primitive: NumericalPrimitive::GroupedAttention,
                    reason: NumericalGeometryFailure::SegmentCount,
                });
            }
        };
        // Null without scratch, which the native entry refuses.
        let scratch = self
            .split_attention_scratch()
            .unwrap_or(std::ptr::null_mut());
        let dtype = if g.weight_dtype() == StoredDType::F32 {
            1
        } else {
            2
        };
        // SAFETY: the caller validated every row and group list as the exact
        // entry does, so each span is addressable by the bound device (caches
        // possibly in pinned host rows) with `position < max_context`; caches and outputs are exclusive borrows,
        // the scratch is the backend's own allocation of the stated size, used
        // by no other kernel, and both tables outlive the call.
        let value = unsafe {
            atlas_hip_split_attention_v1(
                rows.as_ptr(),
                lists,
                used,
                match relation {
                    RowRelation::Separate => 0,
                    RowRelation::Sequence => 1,
                },
                ratio,
                norms.query.0,
                norms.query.1,
                norms.key.0,
                norms.key.1,
                g.heads(),
                g.kv_heads(),
                g.head_dim(),
                g.rotary_dim(),
                g.epsilon(),
                g.rope_base(),
                (g.head_dim() as f64).powf(-0.5) as f32,
                g.max_context(),
                dtype,
                u32::from(numerical::rounds_to_bf16(g.precision())),
                scratch,
                SPLIT_ATTENTION_SCRATCH_BYTES,
            )
        };
        status(Primitive::GroupedAttention, Stage::Execute, value)
    }
}
