use super::*;
use atlas_backend::implementer::qwen4::validate_grouped_attention;

impl GroupedAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_grouped_attention(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        mut cache: GroupedAttentionCache<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_grouped_attention(
            self.device.id(),
            &inputs,
            &norms,
            &g,
            position,
            &cache,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let activations = match (
            source(&inputs.gated_query),
            source(&inputs.key),
            source(&inputs.value),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let (query_norm, key_norm) = match (source(&norms.query), source(&norms.key)) {
            (Ok(a), Ok(b)) => (a, b),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (keys_offset, values_offset, output_offset) =
            (cache.keys.offset(), cache.values.offset(), output.offset());
        let targets = match (
            destination(&mut cache.keys),
            destination(&mut cache.values),
            destination(&mut output),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let scale = (g.head_dim() as f64).powf(-0.5) as f32;
        // SAFETY: validated geometry proves every activation, norm, cache and output
        // span on the bound device and `position < max_context`; the caches (the row of
        // `position` is written in place) and the output are unique exclusive borrows.
        // Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_grouped_attention_v1(
                activations.0,
                inputs.gated_query.offset(),
                activations.1,
                inputs.key.offset(),
                activations.2,
                inputs.value.offset(),
                query_norm,
                norms.query.offset(),
                key_norm,
                norms.key.offset(),
                g.heads(),
                g.kv_heads(),
                g.head_dim(),
                g.rotary_dim(),
                g.epsilon(),
                g.rope_base(),
                scale,
                position,
                g.max_context(),
                if g.weight_dtype() == StoredDType::F32 {
                    1
                } else {
                    2
                },
                u32::from(numerical::rounds_to_bf16(g.precision())),
                targets.0,
                keys_offset,
                targets.1,
                values_offset,
                targets.2,
                output_offset,
            )
        };
        status(Primitive::GroupedAttention, Stage::Execute, value)
    }
}
