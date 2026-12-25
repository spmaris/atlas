use atlas_core::{
    AttentionCompression, AttentionPlan, CompressedSource, CompressorGeometry, CompressorPooling,
    ModelPlan, OperationKind, SelectionSource, StoredDType,
};

use crate::{GenerationError, KvCacheGeometry, KvCacheRole};

#[derive(Clone, Copy)]
pub(super) struct CompressorGeometries {
    pub(super) pre_pool: KvCacheGeometry,
    pub(super) compressed: Option<KvCacheGeometry>,
    pub(super) ratio: u64,
}

/// The cache geometries of one compressor: a pre-pool cache `head_dim *
/// coefficient` wide, `tokens` rows deep, and a compressed cache `head_dim`
/// wide with one row per complete group (absent while there is none).
fn compressor_geometries(
    layer: u32,
    tokens: u64,
    ratio: u32,
    compressor: CompressorGeometry,
) -> Result<CompressorGeometries, GenerationError> {
    let make =
        |role, rows, width| KvCacheGeometry::new(layer, role, rows, 1, width, StoredDType::F32);
    let pre_pool_width = match compressor
        .head_dim()
        .checked_mul(u64::from(compressor.coefficient()))
    {
        Some(value) => value,
        None => {
            return Err(GenerationError::AccountingOverflow {
                quantity: "KV cache bytes",
            });
        }
    };
    let groups = match u64::from(ratio) {
        0 => 0,
        ratio => tokens / ratio,
    };
    let compressed = if groups == 0 {
        None
    } else {
        Some(make(KvCacheRole::KeyValue, groups, compressor.head_dim()))
    };
    Ok(CompressorGeometries {
        pre_pool: make(KvCacheRole::KeyAndValuePlanes, tokens, pre_pool_width),
        compressed,
        ratio: u64::from(ratio),
    })
}

/// The compressed rows a layer attends to, made by itself or by `owner`.
#[derive(Clone, Copy)]
pub(super) struct SharedGeometries {
    pub(super) owner: u32,
    pub(super) ratio: u64,
    /// Present in the owner's own plan.
    pub(super) owned: Option<OwnedGeometries>,
}

#[derive(Clone, Copy)]
pub(super) struct OwnedGeometries {
    /// One row per token, for a compressor that pools more than one.
    pub(super) members: Option<KvCacheGeometry>,
    /// One row per complete group; both absent while there is none.
    pub(super) rows: Option<KvCacheGeometry>,
    pub(super) index_keys: Option<KvCacheGeometry>,
}

fn shared_geometries(
    layer: u32,
    tokens: u64,
    compression: AttentionCompression,
) -> Option<SharedGeometries> {
    let AttentionCompression::Shared {
        ratio,
        compressed,
        selection,
    } = compression
    else {
        return None;
    };
    let ratio = u64::from(ratio);
    let compressor = match compressed {
        CompressedSource::Layer(owner) => {
            return Some(SharedGeometries {
                owner,
                ratio,
                owned: None,
            });
        }
        CompressedSource::Own(compressor) => compressor,
    };
    let make =
        |role, rows, width| KvCacheGeometry::new(layer, role, rows, 1, width, StoredDType::F32);
    let groups = tokens.checked_div(ratio).unwrap_or(0);
    let grouped = |width| (groups > 0).then(|| make(KvCacheRole::KeyValue, groups, width));
    Some(SharedGeometries {
        owner: layer,
        ratio,
        owned: Some(OwnedGeometries {
            members: match compressor.pooling() {
                CompressorPooling::Single => None,
                CompressorPooling::Gate | CompressorPooling::BiasedGate => Some(make(
                    KvCacheRole::KeyAndValuePlanes,
                    tokens,
                    compressor.head_dim(),
                )),
            },
            rows: grouped(compressor.head_dim()),
            index_keys: match selection {
                SelectionSource::Own { indexer, .. } => grouped(indexer.head_dim()),
                SelectionSource::Layer(_) => None,
            },
        }),
    })
}

pub(super) struct LayerPlan {
    pub(super) layer: u32,
    pub(super) primary: KvCacheGeometry,
    pub(super) main: Option<CompressorGeometries>,
    pub(super) indexer: Option<CompressorGeometries>,
    pub(super) shared: Option<SharedGeometries>,
}

impl LayerPlan {
    pub(super) fn geometries(&self) -> Vec<KvCacheGeometry> {
        let mut all = vec![self.primary];
        for compressor in [self.main, self.indexer].into_iter().flatten() {
            all.push(compressor.pre_pool);
            all.extend(compressor.compressed);
        }
        if let Some(owned) = self.shared.and_then(|shared| shared.owned) {
            all.extend(owned.members);
            all.extend(owned.rows);
            all.extend(owned.index_keys);
        }
        all
    }

    fn bytes(&self) -> Result<u64, GenerationError> {
        let mut bytes = 0_u64;
        for geometry in self.geometries() {
            let geometry_bytes = match geometry.total_bytes() {
                Ok(value) => value,
                Err(source) => {
                    return Err(GenerationError::KvGeometry {
                        layer: self.layer,
                        source,
                    });
                }
            };
            bytes = match bytes.checked_add(geometry_bytes) {
                Some(value) => value,
                None => {
                    return Err(GenerationError::AccountingOverflow {
                        quantity: "KV cache bytes",
                    });
                }
            };
        }
        Ok(bytes)
    }
}

pub(super) fn plan_layers(
    plan: &ModelPlan,
    tokens: u64,
) -> Result<Vec<LayerPlan>, GenerationError> {
    let mut layers = Vec::new();
    for planned in plan.operations() {
        let layer = match planned.kind() {
            OperationKind::Attention { layer } => *layer,
            _ => continue,
        };
        // A dense layer keeps key and value planes; a latent layer keeps one
        // shared key row per position, a compressor-only layer adds the pre-pool
        // rows and the compressed rows, and an indexed layer adds the same pair
        // for its indexer.
        let (role, heads, head_dimension) = match planned.attention() {
            Some(AttentionPlan::DensePrefix(dense)) => (
                KvCacheRole::KeyAndValuePlanes,
                dense.heads(),
                dense.head_dimension(),
            ),
            Some(AttentionPlan::LatentSink(latent)) => {
                (KvCacheRole::KeyValue, 1, latent.head_dimension())
            }
            _ => continue,
        };
        let primary =
            KvCacheGeometry::new(layer, role, tokens, heads, head_dimension, StoredDType::F32);
        let (main, indexer) = match planned.attention() {
            Some(AttentionPlan::LatentSink(latent)) => {
                match (latent.compressor_only(), latent.indexed_compressor()) {
                    (Some((ratio, compressor)), _) => {
                        match compressor_geometries(layer, tokens, ratio, compressor) {
                            Ok(main) => (Some(main), None),
                            Err(error) => return Err(error),
                        }
                    }
                    (None, Some((ratio, compressor, index))) => {
                        let main = match compressor_geometries(layer, tokens, ratio, compressor) {
                            Ok(main) => main,
                            Err(error) => return Err(error),
                        };
                        match compressor_geometries(layer, tokens, ratio, index.compressor()) {
                            Ok(indexer) => (Some(main), Some(indexer)),
                            Err(error) => return Err(error),
                        }
                    }
                    (None, None) => (None, None),
                }
            }
            _ => (None, None),
        };
        let shared = match planned.attention() {
            Some(AttentionPlan::LatentSink(latent)) => {
                shared_geometries(layer, tokens, latent.compression())
            }
            _ => None,
        };
        layers.push(LayerPlan {
            layer,
            primary,
            main,
            indexer,
            shared,
        });
    }
    Ok(layers)
}

pub(super) fn layers_bytes(layers: &[LayerPlan]) -> Result<u64, GenerationError> {
    let mut bytes = 0_u64;
    for layer in layers {
        let layer_bytes = match layer.bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        bytes = match bytes.checked_add(layer_bytes) {
            Some(value) => value,
            None => {
                return Err(GenerationError::AccountingOverflow {
                    quantity: "KV cache bytes",
                });
            }
        };
    }
    Ok(bytes)
}

pub fn generation_kv_geometries(
    plan: &ModelPlan,
    rows: u64,
) -> Result<Vec<KvCacheGeometry>, GenerationError> {
    let layers = match plan_layers(plan, rows) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    Ok(layers.iter().flat_map(LayerPlan::geometries).collect())
}

pub fn generation_kv_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, GenerationError> {
    let layers = match plan_layers(plan, rows) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    layers_bytes(&layers)
}
