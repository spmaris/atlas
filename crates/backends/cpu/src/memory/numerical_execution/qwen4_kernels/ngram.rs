use super::*;
use crate::engram::reference_engram_gate;
use crate::qwen4::{NgramDims, NgramParams, ngram_embedding_token};
use atlas_backend::{EngramGateGeometry, EngramGateInputs};

impl NgramEmbeddingExecutionBackend for ReferenceDeviceMemory {
    fn execute_ngram_embedding(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        rows: DeviceAllocationView<'_, Self::Allocation>,
        weights: NgramEmbeddingWeights<'_, Self::Allocation>,
        g: NgramEmbeddingGeometry,
        mut history: DeviceAllocationViewMut<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_ngram_embedding(
            self.device.id(),
            &streams,
            &rows,
            &weights,
            &g,
            &history,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let dtype = g.weight_dtype();
        let (bundle, gathered) = match (read_f32(&streams), read_f32(&rows)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (key, value) = match (
            read_matrix(&weights.key, weights.key_scale.as_ref(), dtype),
            read_matrix(&weights.value, weights.value_scale.as_ref(), dtype),
        ) {
            (Ok(k), Ok(v)) => (k, v),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let vectors = match (
            read_f32_weights(&weights.norm_key, dtype),
            read_f32_weights(&weights.norm_query, dtype),
            read_f32_weights(&weights.norm_conv, dtype),
            read_f32_weights(&weights.conv, dtype),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let mut rolling = match read_mut_f32(&mut history) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let sizes = match (
            usize_of(g.streams()),
            usize_of(g.hidden()),
            usize_of(g.embed_dim()),
            usize_of(g.conv_kernel()),
            usize_of(g.dilation()),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) | (_, _, _, Err(e), _) => {
                return Err(e);
            }
            (_, _, _, _, Err(e)) => return Err(e),
        };
        let dims = NgramDims {
            streams: sizes.0,
            hidden: sizes.1,
            embed_dim: sizes.2,
            conv_kernel: sizes.3,
            dilation: sizes.4,
            epsilon: g.epsilon(),
        };
        let params = NgramParams {
            key,
            value,
            norm_key: &vectors.0,
            norm_query: &vectors.1,
            norm_conv: &vectors.2,
            conv: &vectors.3,
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::NgramEmbedding;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = ngram_embedding_token(
            dims,
            &params,
            &bundle,
            &gathered,
            &mut rolling,
            rounding(g.precision()),
        );
        match write_f32(&mut history, &rolling) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match write_f32(&mut output, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
    fn execute_engram_gate(
        &mut self,
        inputs: EngramGateInputs<'_, Self::Allocation>,
        g: EngramGateGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &inputs, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let hidden = match usize_of(g.hidden()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (streams, projected, mut weights) = match (
            read_f32(&inputs.streams),
            read_f32(&inputs.projected),
            read_f32_weights(&inputs.query_weight, g.weight_dtype()),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        if let Some(key) = &inputs.key_weight {
            match read_f32_weights(key, g.weight_dtype()) {
                Ok(key) => weights.iter_mut().zip(key).for_each(|(w, k)| *w *= k),
                Err(e) => return Err(e),
            }
        }
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::EngramGate;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = reference_engram_gate(hidden, g.epsilon(), &streams, &projected, &weights);
        match write_f32(&mut output, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}
