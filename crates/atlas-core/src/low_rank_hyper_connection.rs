use std::collections::BTreeMap;

use crate::{
    HyperConnectionEpsilon, HyperConnectionPlanError, TensorId, TensorRole, TensorSpec,
    WeightGroup, WeightGroupKind,
    role_check::{FLOAT_DTYPES, FLOAT_OR_ROW_INT8, check_roles},
};

/// Low-rank gated hyper-connection: the site input is the per-stream RMS
/// normalised streams mixed by `up(silu(down(x) / streams))`; with `inject`
/// the sublayer output is added back to each stream scaled by a learned
/// per-stream gate. Without it (the final collapse) only the mixed row is
/// produced.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LowRankHyperConnectionPlan {
    streams: u32,
    hidden: u64,
    rank: u64,
    norm_eps_bits: u32,
    inject: bool,
}

impl LowRankHyperConnectionPlan {
    pub fn new(
        streams: u32,
        hidden: u64,
        rank: u64,
        norm_eps: f32,
        inject: bool,
    ) -> Result<Self, HyperConnectionPlanError> {
        if streams == 0 || hidden == 0 || rank == 0 {
            return Err(HyperConnectionPlanError::ZeroDimension);
        }
        let flat = u64::from(streams).checked_mul(hidden);
        let bytes = flat
            .and_then(|flat| flat.checked_mul(rank))
            .and_then(|elements| elements.checked_mul(4));
        if bytes.is_none() {
            return Err(HyperConnectionPlanError::Geometry);
        }
        if !norm_eps.is_finite() || norm_eps <= 0. {
            return Err(HyperConnectionPlanError::Epsilon {
                field: HyperConnectionEpsilon::Norm,
            });
        }
        Ok(Self {
            streams,
            hidden,
            rank,
            norm_eps_bits: norm_eps.to_bits(),
            inject,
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
    pub const fn rank(self) -> u64 {
        self.rank
    }
    #[must_use]
    pub const fn norm_eps(self) -> f32 {
        f32::from_bits(self.norm_eps_bits)
    }
    #[must_use]
    pub const fn has_inject(self) -> bool {
        self.inject
    }
    #[must_use]
    pub const fn stream_features(self) -> u64 {
        self.streams as u64 * self.hidden
    }

    pub(crate) fn validate_group(
        self,
        expected_kind: &WeightGroupKind,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), HyperConnectionPlanError> {
        if group.kind() != expected_kind {
            return Err(HyperConnectionPlanError::Contract);
        }
        let flat = self.stream_features();
        let mut required = vec![
            (
                TensorRole::HyperConnectionNormalization,
                vec![flat],
                FLOAT_DTYPES,
            ),
            (
                TensorRole::HyperConnectionDownWeight,
                vec![self.rank, flat],
                FLOAT_OR_ROW_INT8,
            ),
            (
                TensorRole::HyperConnectionUpWeight,
                vec![flat, self.rank],
                FLOAT_OR_ROW_INT8,
            ),
        ];
        if self.inject {
            required.push((
                TensorRole::HyperConnectionInjectWeight,
                vec![u64::from(self.streams), flat],
                FLOAT_DTYPES,
            ));
        }
        match check_roles(group, tensors, &required, &[]) {
            Ok(()) => Ok(()),
            Err(_) => Err(HyperConnectionPlanError::Contract),
        }
    }
}
