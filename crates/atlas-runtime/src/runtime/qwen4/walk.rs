use atlas_backend::DeviceAllocation;
use atlas_core::{
    ActivationPrecision, LowRankHyperConnectionPlan, Operation, StoredDType, TokenId, WeightGroupId,
};

use super::embedding_read::PendingEmbedding;
use super::experts_device::DeviceRoute;
use super::ngram::PendingNgramRows;
use super::state::{LayerState, Scratch};
use super::streams::StreamWants;

/// One prompt row in flight: its token, position and the buffers it holds
/// between operations; whatever is left at the end goes back to the pool.
pub(super) struct Row<A> {
    pub(super) token: TokenId,
    pub(super) current: u64,
    /// The sequence the row belongs to: its index into the walk's lanes.
    pub(super) stream: usize,
    pub(super) embedding_read: Option<PendingEmbedding>,
    pub(super) ngram_reads: Vec<Option<PendingNgramRows>>,
    pub(super) bundle: Option<A>,
    pub(super) mixed: Option<A>,
    pub(super) inject: Option<A>,
    pub(super) block: Option<A>,
    pub(super) acc: Option<A>,
    /// The shared expert's input linears, enqueued by the routing operation.
    pub(super) shared: Vec<A>,
    pub(super) mix_group: Option<WeightGroupId>,
    /// A stream combine held back for the mix that follows it: its plan and norm dtype; the
    /// bundle, block and inject it reads stay in place until that mix runs.
    pub(super) combine: Option<(LowRankHyperConnectionPlan, StoredDType)>,
    pub(super) selection: Option<(Vec<usize>, Vec<f32>)>,
    /// The router logits and selection buffer left on the device for `qwen4_row_routed`.
    pub(super) routed: Option<DeviceRoute<A>>,
    /// Whether the language-model head runs for this row and, with `Pick::Each`,
    /// what it returns.
    pub(super) wants: StreamWants,
    pub(super) hidden: u64,
    /// The shared expert group the routing operation already made resident.
    pub(super) prepared: Option<WeightGroupId>,
    /// The mixer's input projections, computed for every row of the chunk at once.
    pub(super) pre: Vec<A>,
    /// Whether a stream collapse keeps the bundle it reads in `kept`.
    pub(super) keep: bool,
    /// The trunk's streams entering its collapse: kept there, or read by the draft input.
    pub(super) kept: Option<A>,
}

impl<A: DeviceAllocation> Row<A> {
    pub(super) const fn new(token: TokenId, current: u64, stream: usize) -> Self {
        Self {
            token,
            current,
            stream,
            embedding_read: None,
            ngram_reads: Vec::new(),
            bundle: None,
            mixed: None,
            inject: None,
            block: None,
            acc: None,
            shared: Vec::new(),
            mix_group: None,
            combine: None,
            selection: None,
            routed: None,
            wants: StreamWants::Logits,
            hidden: 0,
            prepared: None,
            pre: Vec::new(),
            keep: false,
            kept: None,
        }
    }

    /// The model width this row was embedded at.
    pub(super) const fn hidden(&self) -> u64 {
        self.hidden
    }

    pub(super) fn release_into(self, scratch: &mut Scratch<A>) {
        for a in [
            self.bundle,
            self.mixed,
            self.inject,
            self.block,
            self.acc,
            self.kept,
        ]
        .into_iter()
        .flatten()
        .chain(self.shared)
        .chain(self.pre)
        .chain(
            self.routed
                .into_iter()
                .flat_map(|r| [r.logits, r.selection]),
        ) {
            scratch.put(a);
        }
    }
}

/// One sequence's per-layer state and context capacity, as a walk sees it.
pub(super) struct Lane<'a, A> {
    pub(super) layers: &'a mut [LayerState<A>],
    pub(super) capacity: u64,
    /// Per operation, slot `k` takes copies of the in-place pieces after the
    /// lane's row `k`, for every row but the last.
    pub(super) split: Option<&'a mut [Vec<Vec<A>>]>,
}

/// What every row of one operation shares.
#[derive(Clone, Copy)]
pub(super) struct Shared<'a> {
    pub(super) operations: &'a [Operation],
    pub(super) streams: u32,
    pub(super) precision: ActivationPrecision,
    pub(super) capacity: u64,
    /// More than one row: the mixers' output projections wait for `qwen4_rows_post`.
    pub(super) chunked: bool,
}
