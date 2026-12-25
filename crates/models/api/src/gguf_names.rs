//! Translation of the tensor directory of a GGUF file to the tensor names of a
//! published checkpoint. The mechanism is shared; each adapter owns its names.

use atlas_checkpoint::{Gguf, GgufLayout, GgufView};

use crate::{GgufSettingsError, ModelError};

/// Name in the GGUF file, name in the published checkpoint.
pub type GgufName = (&'static str, &'static str);

/// The tensor names of one model family. Names of a layer come after `blk.N.`
/// in the file and after `layers.N.` in the checkpoint.
pub struct GgufNames {
    pub global: &'static [GgufName],
    pub layer: &'static [GgufName],
    /// Those of the names above whose tensors the kernels take only in F32. Some
    /// files store them as Q8_0.
    pub in_f32: &'static [&'static str],
    /// Tensors of a layer that the file stores as I32 and Atlas reads as I64.
    pub widened: &'static [GgufName],
    /// Stacks of one projection of every routed expert of a layer, in MXFP4,
    /// and the name of that projection under `ffn.experts.E.`.
    pub expert_stacks: &'static [GgufName],
}

/// How a GGUF file serves the tensors of the published checkpoint.
#[derive(Debug, Default)]
pub struct GgufTensorMap {
    pub views: Vec<GgufView>,
    /// Tensors of the file that the plan has no use for: draft layers and parts
    /// this adapter does not know.
    pub unused: Vec<String>,
}

impl GgufNames {
    /// Maps the tensors of `gguf`, of which the first `layers` blocks are
    /// executed and each stack holds `experts` experts.
    pub fn map(&self, gguf: &Gguf, layers: u32, experts: u32) -> Result<GgufTensorMap, ModelError> {
        let mut map = GgufTensorMap::default();
        let layout = |name: &str| {
            if self.in_f32.contains(&name) {
                GgufLayout::WholeInF32
            } else {
                GgufLayout::Whole
            }
        };
        for (name, tensor) in gguf.tensors() {
            if let Some(target) = lookup(self.global, name) {
                map.views.push(view(target.to_owned(), name, layout(name)));
                continue;
            }
            let (layer, part) = match layer_part(name) {
                Some((layer, part)) if layer < layers => (layer, part),
                _ => {
                    map.unused.push(name.to_owned());
                    continue;
                }
            };
            if let Some(target) = lookup(self.layer, part) {
                map.views
                    .push(view(format!("layers.{layer}.{target}"), name, layout(part)));
            } else if let Some(target) = lookup(self.widened, part) {
                map.views.push(view(
                    format!("layers.{layer}.{target}"),
                    name,
                    GgufLayout::WidenedToI64,
                ));
            } else if let Some(projection) = lookup(self.expert_stacks, part) {
                if !matches!(tensor.shape(), [stacked, _, _] if *stacked == u64::from(experts)) {
                    return Err(GgufSettingsError::TensorShape {
                        tensor: name.to_owned(),
                        shape: tensor.shape().to_vec(),
                        expected: "expected one matrix per routed expert",
                    }
                    .into());
                }
                for expert in 0..experts {
                    let stem = format!("layers.{layer}.ffn.experts.{expert}.{projection}");
                    let index = u64::from(expert);
                    map.views.push(view(
                        format!("{stem}.weight"),
                        name,
                        GgufLayout::Mxfp4Codes { index },
                    ));
                    map.views.push(view(
                        format!("{stem}.scale"),
                        name,
                        GgufLayout::Mxfp4Scales { index },
                    ));
                }
            } else {
                map.unused.push(name.to_owned());
            }
        }
        Ok(map)
    }
}

fn lookup(names: &[GgufName], source: &str) -> Option<&'static str> {
    names
        .iter()
        .find(|(name, _)| *name == source)
        .map(|(_, target)| *target)
}

fn view(name: String, source: &str, layout: GgufLayout) -> GgufView {
    GgufView {
        name,
        source: source.to_owned(),
        layout,
    }
}

/// Splits `blk.N.part`.
fn layer_part(name: &str) -> Option<(u32, &str)> {
    let (layer, part) = name.strip_prefix("blk.")?.split_once('.')?;
    layer.parse().ok().map(|layer| (layer, part))
}
