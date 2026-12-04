use crate::{AttentionPlanError, IndexerGeometry};

mod group;

/// Edge length of the FP8 scale block; a grouped output projection's rank must
/// be a multiple of it so each group owns whole scale rows.
const SCALE_BLOCK: u64 = 128;

fn positive_finite(value: f64) -> bool {
    value.is_finite() && value > 0.
}

/// YaRN frequency interpolation parameters. Scalars are kept as bits so the
/// plan stays `Eq`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct YarnPlan {
    factor_bits: u64,
    original_sequence_length: u64,
    beta_fast_bits: u64,
    beta_slow_bits: u64,
}

impl YarnPlan {
    pub fn new(
        factor: f64,
        original_sequence_length: u64,
        beta_fast: f64,
        beta_slow: f64,
    ) -> Result<Self, AttentionPlanError> {
        if !positive_finite(factor)
            || original_sequence_length == 0
            || !positive_finite(beta_fast)
            || !positive_finite(beta_slow)
        {
            return Err(AttentionPlanError::LatentNumericalParameters);
        }
        Ok(Self {
            factor_bits: factor.to_bits(),
            original_sequence_length,
            beta_fast_bits: beta_fast.to_bits(),
            beta_slow_bits: beta_slow.to_bits(),
        })
    }
    #[must_use]
    pub const fn factor(self) -> f64 {
        f64::from_bits(self.factor_bits)
    }
    #[must_use]
    pub const fn original_sequence_length(self) -> u64 {
        self.original_sequence_length
    }
    #[must_use]
    pub const fn beta_fast(self) -> f64 {
        f64::from_bits(self.beta_fast_bits)
    }
    #[must_use]
    pub const fn beta_slow(self) -> f64 {
        f64::from_bits(self.beta_slow_bits)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RopePlan {
    base_bits: u64,
    yarn: Option<YarnPlan>,
}

impl RopePlan {
    pub fn new(base: f64, yarn: Option<YarnPlan>) -> Result<Self, AttentionPlanError> {
        if !base.is_finite() || base <= 1. {
            return Err(AttentionPlanError::LatentNumericalParameters);
        }
        Ok(Self {
            base_bits: base.to_bits(),
            yarn,
        })
    }
    #[must_use]
    pub const fn base(self) -> f64 {
        f64::from_bits(self.base_bits)
    }
    #[must_use]
    pub const fn yarn(self) -> Option<YarnPlan> {
        self.yarn
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CompressorGeometry {
    head_dim: u64,
    coefficient: u32,
}

impl CompressorGeometry {
    pub fn new(head_dim: u64, coefficient: u32) -> Result<Self, AttentionPlanError> {
        if head_dim == 0
            || !(1..=2).contains(&coefficient)
            || head_dim.checked_mul(u64::from(coefficient)).is_none()
        {
            return Err(AttentionPlanError::CompressionGeometry);
        }
        Ok(Self {
            head_dim,
            coefficient,
        })
    }
    #[must_use]
    pub const fn head_dim(self) -> u64 {
        self.head_dim
    }
    #[must_use]
    pub const fn coefficient(self) -> u32 {
        self.coefficient
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionCompression {
    None,
    Compressed {
        ratio: u32,
        compressor: CompressorGeometry,
        indexer: Option<IndexerGeometry>,
    },
}

impl AttentionCompression {
    pub fn compressed(
        ratio: u32,
        compressor: CompressorGeometry,
        indexer: Option<IndexerGeometry>,
    ) -> Result<Self, AttentionPlanError> {
        if ratio < 2 {
            return Err(AttentionPlanError::CompressionGeometry);
        }
        Ok(Self::Compressed {
            ratio,
            compressor,
            indexer,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LatentSinkAttentionPlan {
    hidden_size: u64,
    heads: u64,
    head_dimension: u64,
    rotary_dimensions: u64,
    query_rank: u64,
    output_groups: u64,
    output_rank: u64,
    epsilon_bits: u32,
    window: u64,
    rope: RopePlan,
    compression: AttentionCompression,
}

impl LatentSinkAttentionPlan {
    #[allow(
        clippy::too_many_arguments,
        reason = "the plan is the explicit, validated geometry of one attention architecture"
    )]
    pub fn new(
        hidden_size: u64,
        heads: u64,
        head_dimension: u64,
        rotary_dimensions: u64,
        query_rank: u64,
        output_groups: u64,
        output_rank: u64,
        epsilon: f32,
        window: u64,
        rope: RopePlan,
        compression: AttentionCompression,
    ) -> Result<Self, AttentionPlanError> {
        match validate_scalars(
            hidden_size,
            heads,
            head_dimension,
            rotary_dimensions,
            query_rank,
            output_groups,
            output_rank,
            epsilon,
            window,
            compression,
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Self {
            hidden_size,
            heads,
            head_dimension,
            rotary_dimensions,
            query_rank,
            output_groups,
            output_rank,
            epsilon_bits: epsilon.to_bits(),
            window,
            rope,
            compression,
        })
    }
    #[must_use]
    pub const fn hidden_size(self) -> u64 {
        self.hidden_size
    }
    #[must_use]
    pub const fn heads(self) -> u64 {
        self.heads
    }
    #[must_use]
    pub const fn head_dimension(self) -> u64 {
        self.head_dimension
    }
    #[must_use]
    pub const fn rotary_dimensions(self) -> u64 {
        self.rotary_dimensions
    }
    #[must_use]
    pub const fn query_rank(self) -> u64 {
        self.query_rank
    }
    #[must_use]
    pub const fn output_groups(self) -> u64 {
        self.output_groups
    }
    #[must_use]
    pub const fn output_rank(self) -> u64 {
        self.output_rank
    }
    #[must_use]
    pub const fn epsilon(self) -> f32 {
        f32::from_bits(self.epsilon_bits)
    }
    #[must_use]
    pub const fn window(self) -> u64 {
        self.window
    }
    #[must_use]
    pub const fn rope(self) -> RopePlan {
        self.rope
    }
    #[must_use]
    pub const fn compression(self) -> AttentionCompression {
        self.compression
    }
    #[must_use]
    pub const fn query_width(self) -> u64 {
        self.heads * self.head_dimension
    }
    #[must_use]
    pub const fn group_width(self) -> u64 {
        self.query_width() / self.output_groups
    }
    #[must_use]
    pub const fn latent_width(self) -> u64 {
        self.output_groups * self.output_rank
    }
}

fn product(factors: &[u64], error: AttentionPlanError) -> Result<u64, AttentionPlanError> {
    let mut total: u64 = 1;
    for factor in factors {
        total = match total.checked_mul(*factor) {
            Some(value) => value,
            None => return Err(error),
        };
    }
    Ok(total)
}

#[allow(
    clippy::too_many_arguments,
    reason = "every scalar of the plan is validated together"
)]
fn validate_scalars(
    hidden: u64,
    heads: u64,
    head_dimension: u64,
    rotary_dimensions: u64,
    query_rank: u64,
    output_groups: u64,
    output_rank: u64,
    epsilon: f32,
    window: u64,
    compression: AttentionCompression,
) -> Result<(), AttentionPlanError> {
    use AttentionPlanError::{
        CompressionGeometry as Compression, LatentGeometry as Geometry, LatentRotary,
    };
    if [
        hidden,
        heads,
        head_dimension,
        query_rank,
        output_groups,
        output_rank,
        window,
    ]
    .contains(&0)
    {
        return Err(Geometry);
    }
    let query_width = match product(&[heads, head_dimension], Geometry) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if !query_width.is_multiple_of(output_groups) {
        return Err(Geometry);
    }
    let latent_width = match product(&[output_groups, output_rank], Geometry) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    for factors in [
        [query_rank, hidden, 4],
        [query_width, query_rank, 4],
        [head_dimension, hidden, 4],
        [latent_width, query_width / output_groups, 4],
        [hidden, latent_width, 4],
    ] {
        match product(&factors, Geometry) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    if rotary_dimensions == 0
        || !rotary_dimensions.is_multiple_of(2)
        || rotary_dimensions > head_dimension
    {
        return Err(LatentRotary);
    }
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(AttentionPlanError::LatentNumericalParameters);
    }
    if !output_rank.is_multiple_of(SCALE_BLOCK) {
        return Err(AttentionPlanError::OutputRankAlignment { output_rank });
    }
    if let AttentionCompression::Compressed {
        ratio,
        compressor,
        indexer,
    } = compression
    {
        if compressor.head_dim != head_dimension {
            return Err(Compression);
        }
        let ratio = u64::from(ratio);
        let width = u64::from(compressor.coefficient) * compressor.head_dim;
        for factors in [[ratio, width, 4], [width, hidden, 4]] {
            match product(&factors, Compression) {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        if let Some(indexer) = indexer {
            let inner_width =
                u64::from(indexer.compressor().coefficient()) * indexer.compressor().head_dim();
            for factors in [
                [indexer.heads(), indexer.head_dim(), query_rank],
                [indexer.heads(), hidden, 4],
                [ratio, inner_width, 4],
                [inner_width, hidden, 4],
            ] {
                match product(&factors, Compression) {
                    Ok(_) => {}
                    Err(error) => return Err(error),
                }
            }
        }
    }
    Ok(())
}
