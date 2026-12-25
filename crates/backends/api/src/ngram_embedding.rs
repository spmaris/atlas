use crate::numerical::{
    check_mut, check_reads, check_row_scales, checked_eps, float_weight_bytes, invalid,
    matrix_element_bytes, span_bytes,
};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    DeviceMemoryBackend, EngramGateGeometry, EngramGateInputs, NumericalGeometryFailure,
    NumericalOperand, NumericalPrimitive,
};
use atlas_core::{ActivationPrecision, StoredDType};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::NgramEmbedding;

/// Geometry of one layer's n-gram (PLE) embedding for one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NgramEmbeddingGeometry {
    streams: u64,
    hidden: u64,
    embed_dim: u64,
    conv_kernel: u64,
    dilation: u64,
    epsilon: f32,
    precision: ActivationPrecision,
    weight_dtype: StoredDType,
}

impl NgramEmbeddingGeometry {
    #[allow(
        clippy::too_many_arguments,
        reason = "the geometry is the explicit, validated shape of one operation"
    )]
    pub fn new(
        streams: u64,
        hidden: u64,
        embed_dim: u64,
        conv_kernel: u64,
        dilation: u64,
        epsilon: f32,
        precision: ActivationPrecision,
        weight_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match checked_eps(epsilon, PRIMITIVE) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match float_weight_bytes(weight_dtype) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        if conv_kernel < 2 || dilation == 0 {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::ZeroDimension));
        }
        let geometry = Self {
            streams,
            hidden,
            embed_dim,
            conv_kernel,
            dilation,
            epsilon,
            precision,
            weight_dtype,
        };
        match span_bytes(&[streams, hidden, embed_dim], 4, PRIMITIVE) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        match geometry.history_bytes() {
            Ok(_) => Ok(geometry),
            Err(e) => Err(e),
        }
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
    pub const fn embed_dim(&self) -> u64 {
        self.embed_dim
    }
    #[must_use]
    pub const fn conv_kernel(&self) -> u64 {
        self.conv_kernel
    }
    #[must_use]
    pub const fn dilation(&self) -> u64 {
        self.dilation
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
    #[must_use]
    pub const fn width(&self) -> u64 {
        self.streams * self.hidden
    }
    /// Bytes of the F32 conv history: the last `(conv_kernel - 1) * dilation`
    /// normalised inputs, oldest first, `[rows][streams * hidden]`.
    pub fn history_bytes(&self) -> Result<u64, BackendError> {
        span_bytes(
            &[(self.conv_kernel - 1) * self.dilation, self.width()],
            4,
            PRIMITIVE,
        )
    }
}

/// Weights of one layer's n-gram embedding. `key` is `[width, embed_dim]`,
/// `value` is `[hidden, embed_dim]`, the three norms `[width]`, `conv`
/// `[width][conv_kernel]` with tap 0 pairing with the oldest input. A present
/// `key_scale` (`[width]` F32) or `value_scale` (`[hidden]` F32) makes that
/// projection I8 codes, else it is stored as the geometry's weight dtype.
pub struct NgramEmbeddingWeights<'a, A: DeviceAllocation> {
    pub key: DeviceAllocationView<'a, A>,
    pub key_scale: Option<DeviceAllocationView<'a, A>>,
    pub value: DeviceAllocationView<'a, A>,
    pub value_scale: Option<DeviceAllocationView<'a, A>>,
    pub norm_key: DeviceAllocationView<'a, A>,
    pub norm_query: DeviceAllocationView<'a, A>,
    pub norm_conv: DeviceAllocationView<'a, A>,
    pub conv: DeviceAllocationView<'a, A>,
}

/// Per-layer n-gram embedding between the table-row gather and the add into the
/// stream bundle. The caller hashes token history on the host, gathers the
/// selected table rows into one F32 `[embed_dim]` vector and adds the result to
/// every stream (a rounded add).
pub trait NgramEmbeddingExecutionBackend: DeviceMemoryBackend {
    /// `key = rms_norm(key_proj(rows))`, `value = value_proj(rows)`, a signed
    /// square-root gate per stream from `key` against the normed bundle,
    /// `gv = sigmoid(gate) * value` per stream, a dilated causal conv over
    /// `rms_norm(gv)` and `out = gv + conv`. Appends the normed `gv` to
    /// `history`, which the caller zero-fills at the start of every sequence.
    fn execute_ngram_embedding(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        rows: DeviceAllocationView<'_, Self::Allocation>,
        weights: NgramEmbeddingWeights<'_, Self::Allocation>,
        geometry: NgramEmbeddingGeometry,
        history: DeviceAllocationViewMut<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;

    /// `execute_ngram_embedding` of several tokens with the same weights: token
    /// `n` reads `streams[n]` and `rows[n]` and updates `histories[n]` and
    /// `outputs[n]`, each bit-equal to the one-token call; the default makes one
    /// call per token in order.
    fn execute_ngram_embedding_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        rows: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &NgramEmbeddingWeights<'_, Self::Allocation>,
        geometry: NgramEmbeddingGeometry,
        histories: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let count = streams.len();
        if count == 0 || rows.len() != count || histories.len() != count || outputs.len() != count {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for (((bundle, row), history), output) in streams
            .iter()
            .zip(rows)
            .zip(histories.iter_mut())
            .zip(outputs.iter_mut())
        {
            let one = NgramEmbeddingWeights {
                key: weights.key.reborrow(),
                key_scale: weights.key_scale.as_ref().map(|scale| scale.reborrow()),
                value: weights.value.reborrow(),
                value_scale: weights.value_scale.as_ref().map(|scale| scale.reborrow()),
                norm_key: weights.norm_key.reborrow(),
                norm_query: weights.norm_query.reborrow(),
                norm_conv: weights.norm_conv.reborrow(),
                conv: weights.conv.reborrow(),
            };
            self.execute_ngram_embedding(
                bundle.reborrow(),
                row.reborrow(),
                one,
                geometry,
                history.reborrow(),
                output.reborrow(),
            )?;
        }
        Ok(())
    }

    /// `execute_ngram_embedding` of consecutive tokens of one sequence: token `n`
    /// reads `streams[n]` and `rows[n]` and writes `outputs[n]`, and every token
    /// updates the one `history` in order; the default makes one call per token.
    fn execute_ngram_embedding_chunk(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        rows: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &NgramEmbeddingWeights<'_, Self::Allocation>,
        geometry: NgramEmbeddingGeometry,
        mut history: DeviceAllocationViewMut<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let count = streams.len();
        if count == 0 || rows.len() != count || outputs.len() != count {
            return Err(invalid(PRIMITIVE, NumericalGeometryFailure::SegmentCount));
        }
        for ((bundle, row), output) in streams.iter().zip(rows).zip(outputs.iter_mut()) {
            let one = NgramEmbeddingWeights {
                key: weights.key.reborrow(),
                key_scale: weights.key_scale.as_ref().map(|scale| scale.reborrow()),
                value: weights.value.reborrow(),
                value_scale: weights.value_scale.as_ref().map(|scale| scale.reborrow()),
                norm_key: weights.norm_key.reborrow(),
                norm_query: weights.norm_query.reborrow(),
                norm_conv: weights.norm_conv.reborrow(),
                conv: weights.conv.reborrow(),
            };
            self.execute_ngram_embedding(
                bundle.reborrow(),
                row.reborrow(),
                one,
                geometry,
                history.reborrow(),
                output.reborrow(),
            )?;
        }
        Ok(())
    }

    /// The gated add of an Engram layer. For each stream `h` with its key `k`:
    /// `score = sum(h * (q * w) * k) * (rsqrt(mean(h^2) + eps) *
    /// rsqrt(mean(k^2) + eps)) * hidden^-0.5`, where `q` and `w` are the query
    /// and key weights, `gate = sigmoid(sign(score) * sqrt(max(|score|, 1e-6)))`
    /// and `output = h + gate * value`, unrounded. Sums run over 128-element
    /// blocks like those of `HyperConnectionExecutionBackend`.
    fn execute_engram_gate(
        &mut self,
        inputs: EngramGateInputs<'_, Self::Allocation>,
        geometry: EngramGateGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError>;
}

pub fn validate_ngram_embedding<A: DeviceAllocation>(
    device: DeviceId,
    streams: &DeviceAllocationView<'_, A>,
    rows: &DeviceAllocationView<'_, A>,
    weights: &NgramEmbeddingWeights<'_, A>,
    g: &NgramEmbeddingGeometry,
    history: &DeviceAllocationViewMut<'_, A>,
    output: &DeviceAllocationViewMut<'_, A>,
) -> Result<(), BackendError> {
    let element = match float_weight_bytes(g.weight_dtype) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let width = g.width();
    let key_element = matrix_element_bytes(weights.key_scale.as_ref(), element);
    let value_element = matrix_element_bytes(weights.value_scale.as_ref(), element);
    let sizes = (
        span_bytes(&[width], 4, PRIMITIVE),
        span_bytes(&[g.embed_dim], 4, PRIMITIVE),
        span_bytes(&[width, g.embed_dim], key_element, PRIMITIVE),
        span_bytes(&[g.hidden, g.embed_dim], value_element, PRIMITIVE),
        span_bytes(&[width], element, PRIMITIVE),
        span_bytes(&[width, g.conv_kernel], element, PRIMITIVE),
    );
    let (bundle, row_bytes, key, value, norm, conv) = match sizes {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => (a, b, c, d, e, f),
        (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) => return Err(e),
        (_, _, _, Err(e), ..) | (_, _, _, _, Err(e), _) | (_, _, _, _, _, Err(e)) => {
            return Err(e);
        }
    };
    match check_reads(
        device,
        &[
            (streams, bundle, 4, NumericalOperand::Streams),
            (rows, row_bytes, 4, NumericalOperand::Input),
            (&weights.key, key, key_element, NumericalOperand::Weights),
            (
                &weights.value,
                value,
                value_element,
                NumericalOperand::Weights,
            ),
            (
                &weights.norm_key,
                norm,
                element,
                NumericalOperand::NormWeight,
            ),
            (
                &weights.norm_query,
                norm,
                element,
                NumericalOperand::NormWeight,
            ),
            (
                &weights.norm_conv,
                norm,
                element,
                NumericalOperand::NormWeight,
            ),
            (&weights.conv, conv, element, NumericalOperand::ConvWeight),
        ],
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_row_scales(device, weights.key_scale.as_ref(), width, PRIMITIVE) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    match check_row_scales(device, weights.value_scale.as_ref(), g.hidden, PRIMITIVE) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let history_bytes = match g.history_bytes() {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    match check_mut(device, history, history_bytes, NumericalOperand::State) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    check_mut(device, output, bundle, NumericalOperand::Output)
}
