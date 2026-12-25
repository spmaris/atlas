//! What a layer over shared compressed rows needs before it runs: the tensors
//! and geometries of the parts it owns, and caches that hold the rows this
//! position may see.
//!
//! The layer that owns the rows runs its positions in order, so its caches hold
//! exactly the earlier rows. A later layer may find rows of later positions
//! too, because a prompt runs many positions through the owner first. It cuts
//! them at the rows its own position can see.

use atlas_backend::{FakeQuantizationFormat, Fp4Scale};
use atlas_core::{
    AttentionCompression, CandidateRole, CompressedSource, CompressorPooling, LatentIndexer,
    SelectionSource,
};

use super::compressor::first_repeated;
use super::indexer_query::{FloatMaker, ProjectionMaker, RotaryMaker, indexer_query_of};
use super::*;
use crate::{KvCacheRole, SharedRowCaches};

/// Values of a compressed row that share one E4M3 scale. The reference fixes it
/// in its model code, not in the config.
const ROW_GROUP: u64 = 16;
/// Values of an index key or query that share one power-of-two scale.
const INDEX_GROUP: u64 = 32;

pub(super) struct CheckedSharedRows {
    pub(super) ratio: u64,
    /// The layer whose caches hold the rows.
    pub(super) owner_layer: u32,
    /// Present in the layer that makes the rows.
    pub(super) owned: Option<CheckedOwnedRows>,
    pub(super) selection: SelectionSource,
    pub(super) query: Option<IndexerQuery>,
}

pub(super) struct CheckedOwnedRows {
    pub(super) key_value: Located,
    /// The gate and its pool; a group of one token has neither.
    pub(super) pool: Option<(Located, CompressorPoolGeometry)>,
    pub(super) norm: Located,
    pub(super) rotary: TailRotaryGeometry,
    pub(super) fake: Option<KvFakeQuantizationGeometry>,
    pub(super) index_key: Option<CheckedIndexKey>,
}

pub(super) struct CheckedIndexKey {
    pub(super) weight: Located,
    pub(super) norm: Located,
    pub(super) width: u64,
    pub(super) rotary: TailRotaryGeometry,
    pub(super) fake: Option<KvFakeQuantizationGeometry>,
}

/// One position's view of the caches.
#[derive(Clone, Copy)]
pub(super) struct SharedRun {
    pub(super) layer: u32,
    pub(super) window: KvCacheId,
    pub(super) first_row: u64,
    pub(super) caches: SharedRowCaches,
    /// The compressed rows this position sees, the pending one included.
    pub(super) visible: u64,
    /// The first token of the group this step completes, in the owner layer.
    pub(super) group_first: Option<u64>,
}

impl SharedRun {
    /// The caches this step extends.
    pub(super) fn extended(self, owned: Option<&CheckedOwnedRows>) -> [Option<KvCacheId>; 4] {
        let completed = |cache| {
            if self.group_first.is_some() {
                cache
            } else {
                None
            }
        };
        let (members, rows, keys) = match owned {
            Some(owned) => (
                self.caches.members,
                completed(self.caches.rows),
                match owned.index_key {
                    Some(_) => completed(self.caches.index_keys),
                    None => None,
                },
            ),
            None => (None, None, None),
        };
        [Some(self.window), members, rows, keys]
    }

    pub(super) const fn completes(self) -> bool {
        self.group_first.is_some()
    }
}

type Makers<'a> = (
    ProjectionMaker<'a>,
    FloatMaker<'a>,
    FloatMaker<'a>,
    RotaryMaker<'a>,
);

/// Everything of `plan`'s shared rows but the caches; `rows` counts the
/// positions up to and including this one. `None` for any other compression.
pub(super) fn checked_shared_rows(
    (operation, plan, qat, rows): (usize, LatentSinkAttentionPlan, Option<QatMode>, u64),
    (projection, matrix, float_width, rotary): Makers<'_>,
    layer: u32,
) -> Result<Option<CheckedSharedRows>, RuntimeError> {
    let AttentionCompression::Shared {
        ratio,
        compressed,
        selection,
    } = plan.compression()
    else {
        return Ok(None);
    };
    let ratio = u64::from(ratio);
    let fp4 = |elements, group, scale| -> Result<_, RuntimeError> {
        if qat.is_none() {
            return Ok(None);
        }
        let format = FakeQuantizationFormat::Fp4(scale);
        match KvFakeQuantizationGeometry::with_format(elements, group, format) {
            Ok(value) => Ok(Some(value)),
            Err(e) => Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
    };
    let query = match selection {
        SelectionSource::Own { indexer, .. } => {
            let elements = indexer.heads().saturating_mul(indexer.head_dim());
            let finish = match fp4(elements, INDEX_GROUP, Fp4Scale::PowerOfTwo) {
                Ok(Some(geometry)) => QueryFinish::Quantized(geometry),
                Ok(None) => QueryFinish::Plain,
                Err(e) => return Err(e),
            };
            let numerics = if qat.is_some() {
                IndexerNumerics::UpstreamQat
            } else {
                IndexerNumerics::F32
            };
            let shape = (indexer.heads(), indexer.head_dim(), indexer.top_k());
            match indexer_query_of(
                (operation, plan, shape, numerics),
                finish,
                (projection, matrix, rotary),
                rows.saturating_sub(1),
            ) {
                Ok(value) => Some(value),
                Err(e) => return Err(e),
            }
        }
        SelectionSource::Layer(_) => None,
    };
    let compressor = match compressed {
        CompressedSource::Own(compressor) => compressor,
        CompressedSource::Layer(owner_layer) => {
            return Ok(Some(CheckedSharedRows {
                ratio,
                owner_layer,
                owned: None,
                selection,
                query,
            }));
        }
    };
    let (width, hidden) = (plan.head_dimension(), plan.hidden_size());
    // A row stands at the first token of its group.
    let group_start = rows.saturating_sub(ratio);
    let elements = match width.checked_mul(hidden) {
        Some(value) => value,
        None => return Err(contract(operation)),
    };
    let key_value = match matrix(TensorRole::CompressorKeyValueWeight, elements) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    let pool = match compressor.pooling() {
        CompressorPooling::Single => None,
        CompressorPooling::Gate => {
            let gate = match matrix(TensorRole::CompressorGateWeight, elements) {
                Ok(value) => value,
                Err(e) => return Err(e),
            };
            match CompressorPoolGeometry::unbiased(ratio, width) {
                Ok(pool) => Some((gate, pool)),
                Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
            }
        }
        CompressorPooling::BiasedGate => return Err(contract(operation)),
    };
    let norm = match float_width(TensorRole::CompressorNormalization, width) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    let index_key = match selection {
        SelectionSource::Own { indexer, .. } => {
            let key = checked_index_key(
                (operation, indexer, width, group_start),
                (matrix, float_width, rotary),
                &|elements| fp4(elements, INDEX_GROUP, Fp4Scale::PowerOfTwo),
            );
            match key {
                Ok(value) => Some(value),
                Err(e) => return Err(e),
            }
        }
        SelectionSource::Layer(_) => None,
    };
    let row_rotary = match rotary(width, 1, false, group_start) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    let fake = match fp4(width, ROW_GROUP, Fp4Scale::E4m3) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    Ok(Some(CheckedSharedRows {
        ratio,
        owner_layer: layer,
        owned: Some(CheckedOwnedRows {
            key_value,
            pool,
            norm,
            rotary: row_rotary,
            fake,
            index_key,
        }),
        selection,
        query,
    }))
}

type FakeMaker<'a> = &'a dyn Fn(u64) -> Result<Option<KvFakeQuantizationGeometry>, RuntimeError>;

fn checked_index_key(
    (operation, indexer, latent, group_start): (usize, LatentIndexer, u64, u64),
    (matrix, float_width, rotary): (FloatMaker<'_>, FloatMaker<'_>, RotaryMaker<'_>),
    fake: FakeMaker<'_>,
) -> Result<CheckedIndexKey, RuntimeError> {
    let width = indexer.head_dim();
    let elements = match width.checked_mul(latent) {
        Some(value) => value,
        None => return Err(contract(operation)),
    };
    let weight = match matrix(TensorRole::IndexerKeyWeight, elements) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    let norm = match float_width(TensorRole::IndexerKeyNormalization, width) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    let rotary = match rotary(width, 1, false, group_start) {
        Ok(value) => value,
        Err(e) => return Err(e),
    };
    match fake(width) {
        Ok(fake) => Ok(CheckedIndexKey {
            weight,
            norm,
            width,
            rotary,
            fake,
        }),
        Err(e) => Err(e),
    }
}

/// Whether groups of `ROW_GROUP` and `INDEX_GROUP` divide the rows, keys and
/// queries of a layer.
pub(in crate::runtime) fn shared_rows_are_quantizable(plan: LatentSinkAttentionPlan) -> bool {
    match plan.compression() {
        AttentionCompression::Shared { selection, .. } => {
            plan.head_dimension().is_multiple_of(ROW_GROUP)
                && match selection {
                    SelectionSource::Own { indexer, .. } => {
                        indexer.head_dim().is_multiple_of(INDEX_GROUP)
                    }
                    SelectionSource::Layer(_) => true,
                }
        }
        _ => true,
    }
}

impl CheckedSharedRows {
    /// The candidates this layer leaves behind: how many blocks of how many rows.
    pub(super) const fn produces(&self) -> Option<(u32, u32)> {
        match self.selection {
            SelectionSource::Own {
                candidates: CandidateRole::Produce { blocks, block },
                ..
            } => Some((blocks, block)),
            _ => None,
        }
    }

    /// The layer whose candidates bound this layer's choice.
    pub(super) const fn restricted_by(&self) -> Option<u32> {
        match self.selection {
            SelectionSource::Own {
                candidates: CandidateRole::Restrict { from },
                ..
            } => Some(from),
            _ => None,
        }
    }
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Checks every cache of `input` against this position.
    pub(super) fn validate_shared_caches(
        &self,
        operation: usize,
        c: &CheckedLatentAttention,
        (window, caches): (KvCacheId, SharedRowCaches),
        execution: ExecutionContext,
    ) -> Result<SharedRun, RuntimeError> {
        let shared = match &c.shared {
            Some(value) => value,
            None => return Err(contract(operation)),
        };
        let layer = match self.plan.operations().get(operation).map(|o| o.kind()) {
            Some(OperationKind::Attention { layer }) => *layer,
            _ => return Err(contract(operation)),
        };
        let present: Vec<KvCacheId> =
            [Some(window), caches.members, caches.rows, caches.index_keys]
                .into_iter()
                .flatten()
                .collect();
        if let Some(cache) = first_repeated(&present) {
            return Err(kv_error(KvAttentionError::CachesAliased {
                operation,
                cache,
            }));
        }
        let first_row = match self.validate_latent_kv_cache(operation, c, window, execution) {
            Ok(value) => value,
            Err(e) => return Err(e),
        };
        let position = execution.token_position().value();
        let rows = match position.checked_add(1) {
            Some(value) => value,
            None => return Err(contract(operation)),
        };
        let visible = rows / shared.ratio;
        let completes = shared.owned.is_some() && rows.is_multiple_of(shared.ratio);
        let pools = matches!(&shared.owned, Some(owned) if owned.pool.is_some());
        match (caches.members, pools) {
            (Some(members), true) => {
                match self.check_member_cache(operation, members, c.plan.head_dimension(), position)
                {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
            }
            (None, false) => {}
            _ => return Err(kv_error(KvAttentionError::MemberCache { operation })),
        }
        let key_width = shared.query.as_ref().map(|query| query.head_dim);
        let row_width = Some(c.plan.head_dimension());
        for (cache, width) in [(caches.rows, row_width), (caches.index_keys, key_width)] {
            let (cache, width) = match (cache, width) {
                (_, None) => continue,
                (Some(cache), Some(width)) => (cache, width),
                (None, Some(_)) if visible == 0 => continue,
                (None, Some(_)) => {
                    return Err(kv_error(KvAttentionError::CompressedCacheRequired {
                        operation,
                        position,
                    }));
                }
            };
            let at = (operation, shared.owner_layer);
            let (committed, capacity) =
                match self.check_layer_cache(at, cache, KvCacheRole::KeyValue, width) {
                    Ok(value) => value,
                    Err(e) => return Err(e),
                };
            let earlier = visible - u64::from(completes);
            let fits = match shared.owned {
                Some(_) => committed == earlier,
                None => committed >= earlier,
            };
            if !fits {
                return Err(kv_error(KvAttentionError::CompressedRowsMismatch {
                    operation,
                    cache,
                    expected_rows: earlier,
                    committed_rows: committed,
                }));
            }
            if completes && committed >= capacity {
                return Err(kv_error(KvAttentionError::CapacityExhausted {
                    operation,
                    cache,
                    capacity,
                }));
            }
        }
        Ok(SharedRun {
            layer,
            window,
            first_row,
            caches,
            visible,
            group_first: if completes {
                Some(rows - shared.ratio)
            } else {
                None
            },
        })
    }

    fn check_member_cache(
        &self,
        operation: usize,
        cache: KvCacheId,
        width: u64,
        position: u64,
    ) -> Result<(), RuntimeError> {
        let (committed, capacity) =
            match self.check_cache(operation, cache, KvCacheRole::KeyAndValuePlanes, width) {
                Ok(value) => value,
                Err(e) => return Err(e),
            };
        if committed != position {
            return Err(kv_error(KvAttentionError::PositionMismatch {
                operation,
                cache,
                token_position: position,
                committed_rows: committed,
            }));
        }
        if committed >= capacity {
            return Err(kv_error(KvAttentionError::CapacityExhausted {
                operation,
                cache,
                capacity,
            }));
        }
        Ok(())
    }
}
