use std::collections::BTreeMap;

use crate::{
    HyperConnectionSite, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupKind,
};
use thiserror::Error;

/// Which of the three distinct epsilons failed validation. They are separate
/// plan fields and must never be conflated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HyperConnectionEpsilon {
    /// `rsqrt(mean(x^2) + norm_eps)` over the flattened streams.
    Norm,
    /// Added to `pre`, to the softmax and to every Sinkhorn denominator.
    Hc,
    /// The RMS epsilon of the site pre-norm (`attn_norm` / `ffn_norm`).
    SiteNorm,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum HyperConnectionPlanError {
    #[error("hyper-connection streams and hidden width must be non-zero")]
    ZeroDimension,
    #[error("hyper-connection byte or element geometry overflows")]
    Geometry,
    #[error("Sinkhorn iteration count must be at least one")]
    Iterations,
    #[error("hyper-connection {field:?} epsilon must be finite and positive")]
    Epsilon { field: HyperConnectionEpsilon },
    #[error("hyper-connection operations require at least two residual streams")]
    SingleStream,
    #[error("hyper-connection operation does not match its weight-group contract")]
    Contract,
    #[error("hyper-connection plan has {plan} streams but the model declares {declared}")]
    StreamTopology { plan: u32, declared: u32 },
    #[error(
        "all stream mixes must share one pre-mix timing, and exactly a delayed pre mix is collapsed from the carried mix"
    )]
    PreMixTiming,
}

/// Which sublayer's `pre` coefficients mix the streams into a sublayer input.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreMixTiming {
    /// The coefficients the sublayer computes from its own input streams.
    SameSublayer,
    /// The coefficients the previous sublayer computed. The first sublayer of
    /// the stack reads stream 0 alone, and the last sublayer's coefficients
    /// are carried to the stream collapse.
    PreviousSublayer,
}

fn finite_positive(
    value: f32,
    field: HyperConnectionEpsilon,
) -> Result<u32, HyperConnectionPlanError> {
    if !value.is_finite() || value <= 0. {
        return Err(HyperConnectionPlanError::Epsilon { field });
    }
    Ok(value.to_bits())
}

fn geometry(streams: u32, hidden: u64) -> Result<(u64, u64), HyperConnectionPlanError> {
    if streams == 0 || hidden == 0 {
        return Err(HyperConnectionPlanError::ZeroDimension);
    }
    let streams = u64::from(streams);
    let flat = match streams.checked_mul(hidden) {
        Some(value) => value,
        None => return Err(HyperConnectionPlanError::Geometry),
    };
    let mixes = match streams
        .checked_add(2)
        .and_then(|rows| rows.checked_mul(streams))
    {
        Some(value) => value,
        None => return Err(HyperConnectionPlanError::Geometry),
    };
    let matrix = match mixes.checked_mul(flat) {
        Some(value) => value,
        None => return Err(HyperConnectionPlanError::Geometry),
    };
    if matrix.checked_mul(4).is_none() {
        return Err(HyperConnectionPlanError::Geometry);
    }
    Ok((flat, mixes))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HyperConnectionPlan {
    streams: u32,
    hidden: u64,
    sinkhorn_iterations: u32,
    norm_eps_bits: u32,
    hc_eps_bits: u32,
    site_norm_eps_bits: u32,
    pre_mix_timing: PreMixTiming,
}

impl HyperConnectionPlan {
    pub fn new(
        streams: u32,
        hidden: u64,
        sinkhorn_iterations: u32,
        norm_eps: f32,
        hc_eps: f32,
        site_norm_eps: f32,
    ) -> Result<Self, HyperConnectionPlanError> {
        match geometry(streams, hidden) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        if sinkhorn_iterations == 0 {
            return Err(HyperConnectionPlanError::Iterations);
        }
        let norm_eps_bits = match finite_positive(norm_eps, HyperConnectionEpsilon::Norm) {
            Ok(bits) => bits,
            Err(error) => return Err(error),
        };
        let hc_eps_bits = match finite_positive(hc_eps, HyperConnectionEpsilon::Hc) {
            Ok(bits) => bits,
            Err(error) => return Err(error),
        };
        let site_norm_eps_bits =
            match finite_positive(site_norm_eps, HyperConnectionEpsilon::SiteNorm) {
                Ok(bits) => bits,
                Err(error) => return Err(error),
            };
        Ok(Self {
            streams,
            hidden,
            sinkhorn_iterations,
            norm_eps_bits,
            hc_eps_bits,
            site_norm_eps_bits,
            pre_mix_timing: PreMixTiming::SameSublayer,
        })
    }

    #[must_use]
    pub const fn with_pre_mix_timing(mut self, timing: PreMixTiming) -> Self {
        self.pre_mix_timing = timing;
        self
    }
    #[must_use]
    pub const fn pre_mix_timing(self) -> PreMixTiming {
        self.pre_mix_timing
    }

    #[must_use]
    pub const fn streams(self) -> u32 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn sinkhorn_iterations(self) -> u32 {
        self.sinkhorn_iterations
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        f32::from_bits(self.norm_eps_bits)
    }
    #[must_use]
    pub const fn hc_eps(self) -> f32 {
        f32::from_bits(self.hc_eps_bits)
    }
    #[must_use]
    pub const fn site_norm_eps(self) -> f32 {
        f32::from_bits(self.site_norm_eps_bits)
    }
    #[must_use]
    pub const fn stream_features(self) -> u64 {
        self.streams as u64 * self.hidden
    }
    #[must_use]
    pub const fn mix_features(self) -> u64 {
        (self.streams as u64 + 2) * self.streams as u64
    }
    #[must_use]
    pub const fn coefficient_features(self) -> u64 {
        2 * self.streams as u64 + self.streams as u64 * self.streams as u64
    }

    pub(crate) fn validate_group(
        self,
        layer: u32,
        site: HyperConnectionSite,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), HyperConnectionPlanError> {
        if group.kind() != &(WeightGroupKind::HyperConnection { layer, site }) {
            return Err(HyperConnectionPlanError::Contract);
        }
        if group.members().len() != 4 {
            return Err(HyperConnectionPlanError::Contract);
        }
        let mut found_fn = false;
        let mut found_base = false;
        let mut found_scale = false;
        let mut found_norm = false;
        for member in group.members() {
            let tensor = match member.effective_spec(tensors) {
                Some(value) => value,
                None => return Err(HyperConnectionPlanError::Contract),
            };
            if tensor.quantization().is_some() || tensor.packed_layout().is_some() {
                return Err(HyperConnectionPlanError::Contract);
            }
            let mix = self.mix_features();
            let flat = self.stream_features();
            match (member.role(), tensor.stored_dtype(), tensor.shape()) {
                (TensorRole::Weight, StoredDType::F32, shape)
                    if shape == [mix, flat] && !found_fn =>
                {
                    found_fn = true;
                }
                (TensorRole::Auxiliary, StoredDType::F32, shape)
                    if shape == [mix] && !found_base =>
                {
                    found_base = true;
                }
                (TensorRole::Auxiliary, StoredDType::F32, shape)
                    if shape == [3] && !found_scale =>
                {
                    found_scale = true;
                }
                (TensorRole::Normalization, StoredDType::F32 | StoredDType::Bf16, shape)
                    if shape == [self.hidden] && !found_norm =>
                {
                    found_norm = true;
                }
                _ => return Err(HyperConnectionPlanError::Contract),
            }
        }
        if found_fn && found_base && found_scale && found_norm {
            Ok(())
        } else {
            Err(HyperConnectionPlanError::Contract)
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StreamCollapsePlan {
    streams: u32,
    hidden: u64,
    norm_eps_bits: u32,
    hc_eps_bits: u32,
}

impl StreamCollapsePlan {
    pub fn new(
        streams: u32,
        hidden: u64,
        norm_eps: f32,
        hc_eps: f32,
    ) -> Result<Self, HyperConnectionPlanError> {
        match geometry(streams, hidden) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        let norm_eps_bits = match finite_positive(norm_eps, HyperConnectionEpsilon::Norm) {
            Ok(bits) => bits,
            Err(error) => return Err(error),
        };
        let hc_eps_bits = match finite_positive(hc_eps, HyperConnectionEpsilon::Hc) {
            Ok(bits) => bits,
            Err(error) => return Err(error),
        };
        Ok(Self {
            streams,
            hidden,
            norm_eps_bits,
            hc_eps_bits,
        })
    }

    #[must_use]
    pub const fn streams(self) -> u32 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        f32::from_bits(self.norm_eps_bits)
    }
    #[must_use]
    pub const fn hc_eps(self) -> f32 {
        f32::from_bits(self.hc_eps_bits)
    }
    #[must_use]
    pub const fn stream_features(self) -> u64 {
        self.streams as u64 * self.hidden
    }

    pub(crate) fn validate_group(
        self,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), HyperConnectionPlanError> {
        if group.kind() != &WeightGroupKind::StreamCollapse || group.members().len() != 3 {
            return Err(HyperConnectionPlanError::Contract);
        }
        let streams = u64::from(self.streams);
        let flat = self.stream_features();
        let mut found_fn = false;
        let mut found_base = false;
        let mut found_scale = false;
        for member in group.members() {
            let tensor = match member.effective_spec(tensors) {
                Some(value) => value,
                None => return Err(HyperConnectionPlanError::Contract),
            };
            if tensor.quantization().is_some()
                || tensor.packed_layout().is_some()
                || tensor.stored_dtype() != StoredDType::F32
            {
                return Err(HyperConnectionPlanError::Contract);
            }
            match (member.role(), tensor.shape()) {
                (TensorRole::Weight, shape) if shape == [streams, flat] && !found_fn => {
                    found_fn = true;
                }
                (TensorRole::Auxiliary, shape) if shape == [streams] && !found_base => {
                    found_base = true;
                }
                (TensorRole::Auxiliary, shape) if shape == [1] && !found_scale => {
                    found_scale = true;
                }
                _ => return Err(HyperConnectionPlanError::Contract),
            }
        }
        if found_fn && found_base && found_scale {
            Ok(())
        } else {
            Err(HyperConnectionPlanError::Contract)
        }
    }
}

/// A stream collapse without weights: the streams are summed with the `pre`
/// coefficients the last sublayer computed ([`PreMixTiming::PreviousSublayer`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CarriedCollapsePlan {
    streams: u32,
    hidden: u64,
}

impl CarriedCollapsePlan {
    pub fn new(streams: u32, hidden: u64) -> Result<Self, HyperConnectionPlanError> {
        match geometry(streams, hidden) {
            Ok(_) => Ok(Self { streams, hidden }),
            Err(error) => Err(error),
        }
    }

    #[must_use]
    pub const fn streams(self) -> u32 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(self) -> u64 {
        self.hidden
    }
}
