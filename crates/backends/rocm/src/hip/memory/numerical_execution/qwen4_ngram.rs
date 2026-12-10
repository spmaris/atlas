use super::*;
use atlas_backend::implementer::qwen4::validate_ngram_embedding;

impl NgramEmbeddingExecutionBackend for RocmDeviceMemory {
    fn execute_ngram_embedding(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        rows: DeviceAllocationView<'_, Self::Allocation>,
        weights: NgramEmbeddingWeights<'_, Self::Allocation>,
        g: NgramEmbeddingGeometry,
        mut history: DeviceAllocationViewMut<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_ngram_embedding(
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
        let activations = match (source(&streams), source(&rows)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let projections = match (source(&weights.key), source(&weights.value)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let vectors = match (
            source(&weights.norm_key),
            source(&weights.norm_query),
            source(&weights.norm_conv),
            source(&weights.conv),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let (scratch, scratch_bytes) =
            match self.scratch(g.hidden().saturating_add(g.streams()).saturating_mul(4)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let (history_offset, output_offset) = (history.offset(), output.offset());
        let targets = match (destination(&mut history), destination(&mut output)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let gate_scale = (g.hidden() as f64).sqrt() as f32;
        // SAFETY: validated geometry proves every activation, weight, history and
        // output span on the bound device; the history (shifted in place) and the
        // output are unique exclusive borrows. Owners survive launch and sync. The
        // scratch is the backend's own allocation of at least `scratch_bytes`.
        let value = unsafe {
            ffi::atlas_hip_ngram_embedding_v1(
                activations.0,
                streams.offset(),
                activations.1,
                rows.offset(),
                projections.0,
                weights.key.offset(),
                projections.1,
                weights.value.offset(),
                vectors.0,
                weights.norm_key.offset(),
                vectors.1,
                weights.norm_query.offset(),
                vectors.2,
                weights.norm_conv.offset(),
                vectors.3,
                weights.conv.offset(),
                g.streams(),
                g.hidden(),
                g.embed_dim(),
                g.conv_kernel(),
                g.dilation(),
                g.epsilon(),
                gate_scale,
                if g.weight_dtype() == StoredDType::F32 {
                    1
                } else {
                    2
                },
                u32::from(numerical::rounds_to_bf16(g.precision())),
                targets.0,
                history_offset,
                scratch,
                scratch_bytes,
                targets.1,
                output_offset,
            )
        };
        status(Primitive::NgramEmbedding, Stage::Execute, value)
    }
}
