use std::collections::BTreeMap;

use crate::{
    BlockScaledFp8Pair, NgramPlanError, StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup,
    WeightGroupId,
};

/// Values of a table row that share one scale.
const ROW_SCALE_BLOCK: u32 = 32;

/// An Engram layer: hashed table rows for the 2-grams up to the
/// `ngram_size`-grams that end at a token are projected to one key per
/// residual stream and one shared value, and the value is added to every
/// stream through a gate computed from that stream and its key.
///
/// The tokens are hashed as classes of a compressed vocabulary. Every pair of
/// n-gram size and head owns one bucket range of the table, in that order. The
/// table and its scales, if it needs any, are plan tensors addressed by row and
/// belong to no weight group, so they are never made resident.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EngramPlan {
    streams: u32,
    hidden: u64,
    ngram_size: u32,
    heads: u32,
    row_width: u64,
    buckets: Vec<u64>,
    multipliers: Vec<i64>,
    table_rows: u64,
    token_classes: u32,
    pad_token: u32,
    epsilon_bits: u32,
    table: TensorId,
    table_scale: Option<TensorId>,
}

impl EngramPlan {
    #[allow(
        clippy::too_many_arguments,
        reason = "the plan is the explicit, validated geometry of one operation"
    )]
    pub fn new(
        streams: u32,
        hidden: u64,
        ngram_size: u32,
        heads: u32,
        row_width: u64,
        buckets: Vec<u64>,
        multipliers: Vec<i64>,
        token_classes: u32,
        pad_token: u32,
        epsilon: f32,
        table: TensorId,
        table_scale: Option<TensorId>,
    ) -> Result<Self, NgramPlanError> {
        let ranges = u64::from(ngram_size.saturating_sub(1)) * u64::from(heads);
        let rows = buckets
            .iter()
            .try_fold(0_u64, |rows, bucket| rows.checked_add(*bucket));
        let table_rows = match rows {
            Some(rows)
                if streams != 0
                    && hidden != 0
                    && ranges != 0
                    && buckets.len() as u64 == ranges
                    && !buckets.contains(&0)
                    && row_width != 0
                    && row_width.is_multiple_of(u64::from(ROW_SCALE_BLOCK))
                    && token_classes != 0
                    && rows.checked_mul(row_width).is_some()
                    && (u64::from(streams) + 1)
                        .checked_mul(hidden)
                        .and_then(|width| width.checked_mul(ranges))
                        .and_then(|width| width.checked_mul(row_width))
                        .is_some() =>
            {
                rows
            }
            _ => return Err(NgramPlanError::EngramGeometry),
        };
        let newest_class = i64::from(token_classes) - 1;
        let hashable =
            |multiplier: &i64| *multiplier > 0 && newest_class.checked_mul(*multiplier).is_some();
        if multipliers.len() as u64 != u64::from(ngram_size) || !multipliers.iter().all(hashable) {
            return Err(NgramPlanError::EngramMultipliers);
        }
        if !epsilon.is_finite() || epsilon <= 0. {
            return Err(NgramPlanError::Epsilon);
        }
        Ok(Self {
            streams,
            hidden,
            ngram_size,
            heads,
            row_width,
            buckets,
            multipliers,
            table_rows,
            token_classes,
            pad_token,
            epsilon_bits: epsilon.to_bits(),
            table,
            table_scale,
        })
    }

    #[must_use]
    pub const fn streams(&self) -> u32 {
        self.streams
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn ngram_size(&self) -> u32 {
        self.ngram_size
    }
    #[must_use]
    pub const fn heads(&self) -> u32 {
        self.heads
    }
    #[must_use]
    pub const fn row_width(&self) -> u64 {
        self.row_width
    }
    /// Rows of each bucket range: all heads of the 2-grams, then of the
    /// 3-grams, and so on. Ranges follow each other in the table.
    #[must_use]
    pub fn buckets(&self) -> &[u64] {
        &self.buckets
    }
    /// Hash multiplier of each look-back distance, the token itself first. The
    /// product with any token class fits in an `i64`.
    #[must_use]
    pub fn multipliers(&self) -> &[i64] {
        &self.multipliers
    }
    #[must_use]
    pub const fn table_rows(&self) -> u64 {
        self.table_rows
    }
    /// Size of the compressed vocabulary the tokens are hashed over.
    #[must_use]
    pub const fn token_classes(&self) -> u32 {
        self.token_classes
    }
    /// Token whose class stands for look-back positions before the first token.
    #[must_use]
    pub const fn pad_token(&self) -> u32 {
        self.pad_token
    }
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }
    #[must_use]
    pub const fn table(&self) -> TensorId {
        self.table
    }
    /// The E8M0 scales of an E4M3 table. A table read as F32 has none.
    #[must_use]
    pub const fn table_scale(&self) -> Option<TensorId> {
        self.table_scale
    }
    /// Values looked up per token.
    #[must_use]
    pub fn embed_dim(&self) -> u64 {
        self.buckets.len() as u64 * self.row_width
    }

    pub(crate) fn validate_table(
        &self,
        groups: &BTreeMap<WeightGroupId, WeightGroup>,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), NgramPlanError> {
        let shape = [self.table_rows, self.row_width];
        let table_ok = match (tensors.get(&self.table), self.table_scale) {
            (Some(spec), Some(scale)) => {
                spec.stored_dtype() == StoredDType::F8E4M3
                    && spec.packed_layout().is_none()
                    && spec.shape() == shape
                    && spec.quantization().is_some_and(|quantization| {
                        quantization.block_size() == [1, ROW_SCALE_BLOCK]
                            && quantization.scale() == Some(scale)
                    })
            }
            (Some(spec), None) => {
                spec.stored_dtype() == StoredDType::F32 && is_lone_matrix(spec, shape)
            }
            (None, _) => false,
        };
        let scale_shape = [self.table_rows, self.row_width / u64::from(ROW_SCALE_BLOCK)];
        let scale_ok = |scale| match tensors.get(&scale) {
            Some(spec) => {
                spec.stored_dtype() == StoredDType::F8E8M0
                    && spec.packed_layout().is_none()
                    && spec.quantization().is_none()
                    && spec.shape() == scale_shape
            }
            None => false,
        };
        let scale = self.table_scale.map(|scale| (scale, scale_ok(scale)));
        for (tensor, valid) in std::iter::once((self.table, table_ok)).chain(scale) {
            let grouped = groups
                .values()
                .any(|group| group.tensors().any(|member| member == tensor));
            if !valid || grouped {
                return Err(NgramPlanError::TableTensor { tensor });
            }
        }
        Ok(())
    }

    pub(crate) fn validate_group(
        &self,
        group: &WeightGroup,
        tensors: &BTreeMap<TensorId, TensorSpec>,
    ) -> Result<(), NgramPlanError> {
        let role_error = |role| NgramPlanError::TensorRole { role };
        let find = |role: TensorRole| {
            let mut members = group.members().filter(|member| member.role() == role);
            match (members.next(), members.next()) {
                (Some(member), None) => match member.effective_spec(tensors) {
                    Some(spec) => Ok(spec),
                    None => Err(role_error(role)),
                },
                _ => Err(role_error(role)),
            }
        };
        let weight = match find(TensorRole::EngramKeyValueWeight) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let holds = |role| group.members().any(|member| member.role() == role);
        let outputs = (u64::from(self.streams) + 1) * self.hidden;
        // A projection stored without a companion has no scale role.
        let scaled = holds(TensorRole::EngramKeyValueScale)
            || !is_lone_matrix(&weight, [outputs, self.embed_dim()]);
        if scaled {
            let scale = match find(TensorRole::EngramKeyValueScale) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            match BlockScaledFp8Pair::new(&weight, &scale) {
                Ok(pair)
                    if pair.out_features() == outputs && pair.in_features() == self.embed_dim() => {
                }
                _ => return Err(role_error(TensorRole::EngramKeyValueWeight)),
            }
        }
        let gate: &[TensorRole] = if holds(TensorRole::EngramGateWeight) {
            &[TensorRole::EngramGateWeight]
        } else {
            &[TensorRole::EngramQueryWeight, TensorRole::EngramKeyWeight]
        };
        for role in gate.iter().copied() {
            let spec = match find(role) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            if spec.shape() != [u64::from(self.streams), self.hidden]
                || !matches!(spec.stored_dtype(), StoredDType::F32 | StoredDType::Bf16)
                || spec.quantization().is_some()
                || spec.packed_layout().is_some()
            {
                return Err(role_error(role));
            }
        }
        match group.members().find(|member| {
            !matches!(
                member.role(),
                TensorRole::EngramKeyValueWeight | TensorRole::EngramKeyValueScale
            ) && !gate.contains(&member.role())
        }) {
            Some(member) => Err(role_error(member.role())),
            None => Ok(()),
        }
    }
}

/// Whether `spec` is a matrix of `shape` that is read without a companion.
fn is_lone_matrix(spec: &TensorSpec, shape: [u64; 2]) -> bool {
    spec.stored_dtype().is_lone_matrix()
        && spec.packed_layout().is_none()
        && spec.quantization().is_none()
        && spec.shape() == shape
}
