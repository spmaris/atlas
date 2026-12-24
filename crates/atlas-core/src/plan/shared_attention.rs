use std::collections::BTreeMap;

use super::{Operation, OperationKind};
use crate::{
    AttentionCompression, AttentionPlan, AttentionPlanError, CandidateRole, CompressedSource,
    LatentSinkAttentionPlan, PlanError, SelectionSource,
};

type EarlierLayers = BTreeMap<u32, LatentSinkAttentionPlan>;

/// Checks that every layer which reads compressed rows, a selection or
/// candidates of another layer names an earlier one that owns them. Operations
/// run in order, so an earlier operation has written them at this position.
pub(super) fn validate_shared_attention(
    operations: &[Operation],
    offset: usize,
) -> Result<(), PlanError> {
    let mut earlier = EarlierLayers::new();
    for (index, operation) in operations.iter().enumerate() {
        let (layer, plan) = match (operation.kind(), operation.attention()) {
            (OperationKind::Attention { layer }, Some(AttentionPlan::LatentSink(plan))) => {
                (*layer, plan)
            }
            _ => continue,
        };
        match validate_sources(layer, plan, &earlier) {
            Ok(()) => {}
            Err(source) => {
                return Err(PlanError::Attention {
                    operation: offset + index,
                    source,
                });
            }
        }
        earlier.insert(layer, plan);
    }
    Ok(())
}

fn validate_sources(
    layer: u32,
    plan: LatentSinkAttentionPlan,
    earlier: &EarlierLayers,
) -> Result<(), AttentionPlanError> {
    let AttentionCompression::Shared {
        ratio,
        compressed,
        selection,
    } = plan.compression()
    else {
        return Ok(());
    };
    if let CompressedSource::Layer(source_layer) = compressed {
        let source = match source_plan(layer, source_layer, earlier) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let source_ratio = match source.compression() {
            AttentionCompression::Shared {
                ratio,
                compressed: CompressedSource::Own(_),
                ..
            } => ratio,
            _ => {
                return Err(AttentionPlanError::SourceNotOwner {
                    layer,
                    source_layer,
                });
            }
        };
        if source_ratio != ratio {
            return Err(AttentionPlanError::SourceRatio {
                layer,
                source_layer,
                ratio,
                source_ratio,
            });
        }
        // The stored rows and index keys carry the source's rotation.
        if source.head_dimension() != plan.head_dimension()
            || source.rotary_dimensions() != plan.rotary_dimensions()
            || source.rope() != plan.rope()
            || !index_keys_fit(source, selection)
        {
            return Err(AttentionPlanError::SourceGeometry {
                layer,
                source_layer,
            });
        }
    }
    let rows = rows_owner(layer, compressed);
    match selection {
        SelectionSource::Layer(source_layer) => {
            let source = match source_plan(layer, source_layer, earlier) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            match source.compression() {
                AttentionCompression::Shared {
                    compressed,
                    selection: SelectionSource::Own { .. },
                    ..
                } => same_rows(layer, rows, source_layer, compressed),
                _ => Err(AttentionPlanError::SourceNotOwner {
                    layer,
                    source_layer,
                }),
            }
        }
        SelectionSource::Own {
            candidates: CandidateRole::Restrict { from },
            ..
        } => match earlier.get(&from).map(|source| source.compression()) {
            Some(AttentionCompression::Shared {
                compressed,
                selection:
                    SelectionSource::Own {
                        candidates: CandidateRole::Produce { .. },
                        ..
                    },
                ..
            }) => same_rows(layer, rows, from, compressed),
            _ => Err(AttentionPlanError::MissingCandidates {
                layer,
                source_layer: from,
            }),
        },
        SelectionSource::Own { .. } => Ok(()),
    }
}

fn source_plan(
    layer: u32,
    source_layer: u32,
    earlier: &EarlierLayers,
) -> Result<LatentSinkAttentionPlan, AttentionPlanError> {
    match earlier.get(&source_layer) {
        Some(plan) if source_layer < layer => Ok(*plan),
        _ => Err(AttentionPlanError::SourceNotEarlier {
            layer,
            source_layer,
        }),
    }
}

const fn rows_owner(layer: u32, compressed: CompressedSource) -> u32 {
    match compressed {
        CompressedSource::Own(_) => layer,
        CompressedSource::Layer(source) => source,
    }
}

/// An indexer over another layer's rows scores the index keys that layer made
/// with its own indexer, so both must agree on the key width.
fn index_keys_fit(source: LatentSinkAttentionPlan, selection: SelectionSource) -> bool {
    match (source.compression(), selection) {
        (_, SelectionSource::Layer(_)) => true,
        (
            AttentionCompression::Shared {
                selection: SelectionSource::Own { indexer: keys, .. },
                ..
            },
            SelectionSource::Own { indexer, .. },
        ) => keys.head_dim() == indexer.head_dim(),
        _ => false,
    }
}

/// A selection and a candidate mask number the rows of one owner.
fn same_rows(
    layer: u32,
    rows: u32,
    source_layer: u32,
    compressed: CompressedSource,
) -> Result<(), AttentionPlanError> {
    if rows_owner(source_layer, compressed) == rows {
        Ok(())
    } else {
        Err(AttentionPlanError::SelectionRows {
            layer,
            source_layer,
        })
    }
}
