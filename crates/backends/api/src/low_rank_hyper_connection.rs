use crate::numerical::{
    check_mut, check_reads, check_row_scales, checked_eps, float_weight_bytes, invalid,
    matrix_element_bytes, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, NumericalGeometryFailure, NumericalOperand, NumericalPrimitive,
};
use atlas_core::{ActivationPrecision, StoredDType};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::LowRankHyperConnection;

/// Geometry of one low-rank gated hyper-connection site: `streams` residual
/// streams of `hidden` values, a `rank`-wide bottleneck, all weights in one
/// stored dtype.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowRankHyperGeometry {
    streams: u64,
    hidden: u64,
    rank: u64,
    epsilon: f32,
    precision: ActivationPrecision,
    weight_dtype: StoredDType,
}

impl LowRankHyperGeometry {
    pub fn new(
        streams: u64,
        hidden: u64,
        rank: u64,
        epsilon: f32,
        precision: ActivationPrecision,
        weight_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match checked_eps(epsilon, PRIMITIVE) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let element = match float_weight_bytes(weight_dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match span_bytes(&[streams, hidden, rank], element.max(4), PRIMITIVE) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        Ok(Self {
            streams,
            hidden,
            rank,
            epsilon,
            precision,
            weight_dtype,
        })
    }

    #[must_use]
    pub const fn streams(&self) -> u64 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn rank(&self) -> u64 {
        self.rank
    }
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }
    #[must_use]
    pub const fn precision(&self) -> ActivationPrecision {
        self.precision
    }
    #[must_use]
    pub const fn weight_dtype(&self) -> StoredDType {
        self.weight_dtype
    }
    /// Values of the whole stream bundle.
    #[must_use]
    pub const fn width(&self) -> u64 {
        self.streams * self.hidden
    }
}

/// The three weights every mix needs. `norm` is `[streams * hidden]`, `down`
/// is `[rank, streams * hidden]`, `up` is `[streams * hidden, rank]`. A
/// present `down_scale` (`[rank]` F32) or `up_scale` (`[streams * hidden]` F32)
/// makes that matrix I8 codes, else it is stored as the geometry's weight dtype.
pub struct LowRankHyperWeights<'a, A: DeviceAllocation> {
    pub norm: DeviceAllocationView<'a, A>,
    pub down: DeviceAllocationView<'a, A>,
    pub down_scale: Option<DeviceAllocationView<'a, A>>,
    pub up: DeviceAllocationView<'a, A>,
    pub up_scale: Option<DeviceAllocationView<'a, A>>,
}

/// `[streams, streams * hidden]` inject projection and its `[streams]` output.
pub struct HyperInject<'a, A: DeviceAllocation> {
    pub weights: DeviceAllocationView<'a, A>,
    pub output: DeviceAllocationViewMut<'a, A>,
}

/// Low-rank gated hyper-connection of the Qwen4 text model. Stream bundles are
/// `[streams][hidden]` F32. Sums add left to right with no fused multiply-add;
/// every PyTorch bf16 tensor boundary rounds under `ActivationPrecision::Bf16`.
pub trait LowRankHyperConnectionExecutionBackend: DeviceMemoryBackend {
    /// Mix of one site. `hn = rms_norm_group(x, 1 + norm)` per stream,
    /// `m = sigmoid(up(silu(down(hn) / streams)))`,
    /// `mixed[j] = (sum_s m[s][j] * hn[s][j]) / streams`. With `inject`,
    /// also `inject[s] = 2 * sigmoid(inject_weights(hn)[s] / streams)`. The
    /// un-normed bundle stays the caller's input to combine.
    fn execute_low_rank_hyper_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        inject: Option<HyperInject<'_, Self::Allocation>>,
        geometry: LowRankHyperGeometry,
        mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_low_rank_hyper_mix` of several bundles with the same weights;
    /// `inject_outputs` is empty or one per bundle, as is `mixed`. Every output
    /// is bit-equal to the one-bundle call; the default makes those calls in order.
    fn execute_low_rank_hyper_mix_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &LowRankHyperWeights<'_, Self::Allocation>,
        inject_weights: Option<DeviceAllocationView<'_, Self::Allocation>>,
        inject_outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        geometry: LowRankHyperGeometry,
        mixed: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let injects = inject_weights.is_some();
        if mixed.len() != streams.len() || (injects && inject_outputs.len() != streams.len()) {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (row, (bundle, out)) in streams.iter().zip(mixed.iter_mut()).enumerate() {
            let inject = match (&inject_weights, inject_outputs.get_mut(row)) {
                (Some(weights), Some(output)) => Some(HyperInject {
                    weights: weights.reborrow(),
                    output: output.reborrow(),
                }),
                _ => None,
            };
            let one = LowRankHyperWeights {
                norm: weights.norm.reborrow(),
                down: weights.down.reborrow(),
                down_scale: weights.down_scale.as_ref().map(|scale| scale.reborrow()),
                up: weights.up.reborrow(),
                up_scale: weights.up_scale.as_ref().map(|scale| scale.reborrow()),
            };
            self.execute_low_rank_hyper_mix(
                bundle.reborrow(),
                one,
                inject,
                geometry,
                out.reborrow(),
            )?;
        }
        Ok(())
    }

    /// Final collapse of the bundle to one hidden vector: the same mix with no
    /// inject output.
    fn execute_low_rank_hyper_collapse(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        geometry: LowRankHyperGeometry,
        mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `out[s][j] = x[s][j] + block[j] * inject[s]` from the un-normed bundle.
    fn execute_low_rank_hyper_combine(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        block_output: DeviceAllocationView<'_, Self::Allocation>,
        inject: DeviceAllocationView<'_, Self::Allocation>,
        geometry: LowRankHyperGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_low_rank_hyper_combine` into `combined`, then `execute_low_rank_hyper_mix` of `combined`;
    /// outputs are bit-equal to the two calls, which the default makes in order.
    #[allow(
        clippy::too_many_arguments,
        reason = "the combine and the mix keep their own operands"
    )]
    fn execute_low_rank_hyper_combine_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        block_output: DeviceAllocationView<'_, Self::Allocation>,
        block_inject: DeviceAllocationView<'_, Self::Allocation>,
        combine_geometry: LowRankHyperGeometry,
        mut combined: DeviceAllocationViewMut<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        inject: Option<HyperInject<'_, Self::Allocation>>,
        geometry: LowRankHyperGeometry,
        mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.execute_low_rank_hyper_combine(
            streams,
            block_output,
            block_inject,
            combine_geometry,
            combined.reborrow(),
        )?;
        self.execute_low_rank_hyper_mix(combined.as_view(), weights, inject, geometry, mixed)
    }

    /// `execute_low_rank_hyper_combine` for several tokens: token `n` reads
    /// `streams[n]`, `block_outputs[n]` and `injects[n]` and writes
    /// `outputs[n]`; the default makes one call per token in order.
    fn execute_low_rank_hyper_combine_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        block_outputs: &[DeviceAllocationView<'_, Self::Allocation>],
        injects: &[DeviceAllocationView<'_, Self::Allocation>],
        geometry: LowRankHyperGeometry,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let rows = streams.len();
        if rows == 0
            || block_outputs.len() != rows
            || injects.len() != rows
            || outputs.len() != rows
        {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (((x, block), inject), output) in streams
            .iter()
            .zip(block_outputs)
            .zip(injects)
            .zip(outputs.iter_mut())
        {
            self.execute_low_rank_hyper_combine(
                x.reborrow(),
                block.reborrow(),
                inject.reborrow(),
                geometry,
                output.reborrow(),
            )?;
        }
        Ok(())
    }
}

/// Spans of a mix, with inject for the block mix and without for the collapse.
pub fn validate_low_rank_mix<A: DeviceAllocation>(
    device: DeviceId,
    streams: &DeviceAllocationView<'_, A>,
    weights: &LowRankHyperWeights<'_, A>,
    inject: Option<&HyperInject<'_, A>>,
    g: &LowRankHyperGeometry,
    mixed: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let width = g.width();
    let f32_width = match span_bytes(&[width], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let weight_width = match span_bytes(&[width], element, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let down_element = matrix_element_bytes(weights.down_scale.as_ref(), element);
    let up_element = matrix_element_bytes(weights.up_scale.as_ref(), element);
    let sizes = (
        span_bytes(&[width, g.rank], down_element, PRIMITIVE),
        span_bytes(&[width, g.rank], up_element, PRIMITIVE),
    );
    let (down, up) = match sizes {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => return Err(e),
    };
    match check_reads(
        device,
        &[
            (streams, f32_width, 4, NumericalOperand::Streams),
            (
                &weights.norm,
                weight_width,
                element,
                NumericalOperand::NormWeight,
            ),
            (
                &weights.down,
                down,
                down_element,
                NumericalOperand::DownWeights,
            ),
            (&weights.up, up, up_element, NumericalOperand::UpWeights),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_row_scales(device, weights.down_scale.as_ref(), g.rank, PRIMITIVE) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_row_scales(device, weights.up_scale.as_ref(), width, PRIMITIVE) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let hidden_bytes = match span_bytes(&[g.hidden], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_mut(device, mixed, hidden_bytes, NumericalOperand::Output) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    if let Some(site) = inject {
        let inject_matrix = match span_bytes(&[g.streams, width], element, PRIMITIVE) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match check_reads(
            device,
            &[(
                &site.weights,
                inject_matrix,
                element,
                NumericalOperand::InjectWeights,
            )],
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let inject_bytes = match span_bytes(&[g.streams], 4, PRIMITIVE) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match check_mut(device, &site.output, inject_bytes, NumericalOperand::Inject) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub fn validate_low_rank_combine<A: DeviceAllocation>(
    device: DeviceId,
    streams: &DeviceAllocationView<'_, A>,
    block_output: &DeviceAllocationView<'_, A>,
    inject: &DeviceAllocationView<'_, A>,
    g: &LowRankHyperGeometry,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let bundle = match span_bytes(&[g.streams, g.hidden], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let hidden = match span_bytes(&[g.hidden], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let per_stream = match span_bytes(&[g.streams], 4, PRIMITIVE) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_reads(
        device,
        &[
            (streams, bundle, 4, NumericalOperand::Streams),
            (block_output, hidden, 4, NumericalOperand::Sublayer),
            (inject, per_stream, 4, NumericalOperand::Inject),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_mut(device, output, bundle, NumericalOperand::Output) {
        Ok(()) => Ok(()),
        Err(e) => Err(e),
    }
}
