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
        match super::qwen4_linear::refuse_mixed_int8(
            weights.key_scale.is_some(),
            weights.value_scale.is_some(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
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
        let scales = match (
            super::qwen4_linear::scales_source(weights.key_scale.as_ref()),
            super::qwen4_linear::scales_source(weights.value_scale.as_ref()),
        ) {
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
                scales.0.0,
                scales.0.1,
                scales.1.0,
                scales.1.1,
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

    fn execute_ngram_embedding_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        rows: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &NgramEmbeddingWeights<'_, Self::Allocation>,
        g: NgramEmbeddingGeometry,
        histories: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let count = streams.len();
        if count == 0
            || rows.len() != count
            || histories.len() != count
            || outputs.len() != count
            || u32::try_from(count).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::NgramEmbedding,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        super::qwen4_linear::refuse_mixed_int8(
            weights.key_scale.is_some(),
            weights.value_scale.is_some(),
        )?;
        let mut inputs = [const { Vec::new() }; 2];
        let mut offsets = [const { Vec::new() }; 4];
        let mut targets = [const { Vec::new() }; 2];
        for (((bundle, row), history), output) in streams
            .iter()
            .zip(rows)
            .zip(histories.iter_mut())
            .zip(outputs.iter_mut())
        {
            validate_ngram_embedding(self.device.id(), bundle, row, weights, &g, history, output)?;
            for (i, view) in [bundle, row].into_iter().enumerate() {
                inputs[i].push(source(view)?);
                offsets[i].push(view.offset());
            }
            offsets[2].push(history.offset());
            offsets[3].push(output.offset());
            targets[0].push(destination(history)?);
            targets[1].push(destination(output)?);
        }
        let key = (source(&weights.key)?, source(&weights.value)?);
        let scales = (
            super::qwen4_linear::scales_source(weights.key_scale.as_ref())?,
            super::qwen4_linear::scales_source(weights.value_scale.as_ref())?,
        );
        let vectors = (
            source(&weights.norm_key)?,
            source(&weights.norm_query)?,
            source(&weights.norm_conv)?,
            source(&weights.conv)?,
        );
        // One launch serves up to 16 tokens, each with its own scratch.
        let per_row = g.hidden().saturating_add(g.streams()).saturating_mul(4);
        let (scratch, scratch_bytes) =
            self.scratch(per_row.saturating_mul(count.min(16) as u64))?;
        bind_device(self.ordinal)?;
        let gate_scale = (g.hidden() as f64).sqrt() as f32;
        // SAFETY: each token is validated as `execute_ngram_embedding` validates one, proving
        // its spans on the bound device; histories and outputs are distinct exclusive borrows
        // and the pointer vectors outlive the call. The scratch is the backend's own allocation.
        let value = unsafe {
            ffi::atlas_hip_ngram_embedding_rows_v1(
                inputs[0].as_ptr(),
                offsets[0].as_ptr(),
                inputs[1].as_ptr(),
                offsets[1].as_ptr(),
                count as u32,
                key.0,
                weights.key.offset(),
                key.1,
                weights.value.offset(),
                scales.0.0,
                scales.0.1,
                scales.1.0,
                scales.1.1,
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
                targets[0].as_ptr(),
                offsets[2].as_ptr(),
                scratch,
                scratch_bytes,
                targets[1].as_ptr(),
                offsets[3].as_ptr(),
            )
        };
        status(Primitive::NgramEmbedding, Stage::Execute, value)
    }

    fn execute_ngram_embedding_chunk(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        rows: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &NgramEmbeddingWeights<'_, Self::Allocation>,
        g: NgramEmbeddingGeometry,
        mut history: DeviceAllocationViewMut<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let count = streams.len();
        if count == 0
            || rows.len() != count
            || outputs.len() != count
            || u32::try_from(count).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::NgramEmbedding,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        super::qwen4_linear::refuse_mixed_int8(
            weights.key_scale.is_some(),
            weights.value_scale.is_some(),
        )?;
        let mut inputs = [const { Vec::new() }; 2];
        let mut offsets = [const { Vec::new() }; 3];
        let mut targets = Vec::with_capacity(count);
        for ((bundle, row), output) in streams.iter().zip(rows).zip(outputs.iter_mut()) {
            validate_ngram_embedding(self.device.id(), bundle, row, weights, &g, &history, output)?;
            for (i, view) in [bundle, row].into_iter().enumerate() {
                inputs[i].push(source(view)?);
                offsets[i].push(view.offset());
            }
            offsets[2].push(output.offset());
            targets.push(destination(output)?);
        }
        let history_offset = history.offset();
        let state = destination(&mut history)?;
        let key = (source(&weights.key)?, source(&weights.value)?);
        let scales = (
            super::qwen4_linear::scales_source(weights.key_scale.as_ref())?,
            super::qwen4_linear::scales_source(weights.value_scale.as_ref())?,
        );
        let vectors = (
            source(&weights.norm_key)?,
            source(&weights.norm_query)?,
            source(&weights.norm_conv)?,
            source(&weights.conv)?,
        );
        // One launch serves up to 64 tokens, each with its own key, value and norms.
        let per_row = g
            .width()
            .saturating_add(g.hidden())
            .saturating_add(g.streams())
            .saturating_mul(4);
        let (scratch, scratch_bytes) =
            self.scratch(per_row.saturating_mul(count.min(64) as u64))?;
        bind_device(self.ordinal)?;
        let gate_scale = (g.hidden() as f64).sqrt() as f32;
        // SAFETY: each token is validated as `execute_ngram_embedding` validates one, proving
        // its spans on the bound device; the history and the outputs are distinct exclusive
        // borrows and the pointer vectors outlive the call. The scratch is the backend's own
        // allocation.
        let value = unsafe {
            ffi::atlas_hip_ngram_embedding_chunk_v1(
                inputs[0].as_ptr(),
                offsets[0].as_ptr(),
                inputs[1].as_ptr(),
                offsets[1].as_ptr(),
                count as u32,
                key.0,
                weights.key.offset(),
                key.1,
                weights.value.offset(),
                scales.0.0,
                scales.0.1,
                scales.1.0,
                scales.1.1,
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
                state,
                history_offset,
                scratch,
                scratch_bytes,
                targets.as_ptr(),
                offsets[2].as_ptr(),
            )
        };
        status(Primitive::NgramEmbedding, Stage::Execute, value)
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
        let (streams, projected, query, key) = match (
            source(&inputs.streams),
            source(&inputs.projected),
            source(&inputs.query_weight),
            // A null key weight tells the kernel that the query weight is the product.
            inputs
                .key_weight
                .as_ref()
                .map_or(Ok(std::ptr::null()), |key| source(key)),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let offset = output.offset();
        let target = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves every operand span has exactly the
        // elements the kernel reads or writes; the output is a unique exclusive
        // borrow. Owners survive launch and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_engram_gate_v1(
                streams,
                inputs.streams.offset(),
                projected,
                inputs.projected.offset(),
                query,
                inputs.query_weight.offset(),
                key,
                inputs.key_weight.as_ref().map_or(0, |key| key.offset()),
                u32::from(g.weight_dtype() == StoredDType::Bf16),
                g.streams(),
                g.hidden(),
                g.epsilon(),
                target,
                offset,
            )
        };
        status(Primitive::EngramGate, Stage::Execute, value)
    }
}
