use super::*;
use crate::qwen4::{AttentionDims, attend_token};

impl GroupedAttentionExecutionBackend for ReferenceDeviceMemory {
    fn execute_grouped_attention(
        &mut self,
        inputs: GroupedAttentionInputs<'_, Self::Allocation>,
        norms: GroupedAttentionNorms<'_, Self::Allocation>,
        g: GroupedAttentionGeometry,
        position: u64,
        mut cache: GroupedAttentionCache<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_grouped_attention(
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
        let dtype = g.weight_dtype();
        let activations = match (
            read_f32(&inputs.gated_query),
            read_f32(&inputs.key),
            read_f32(&inputs.value),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let norm_weights = match (
            read_f32_weights(&norms.query, dtype),
            read_f32_weights(&norms.key, dtype),
        ) {
            (Ok(q), Ok(k)) => (q, k),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let (mut keys, mut values) = match (
            read_mut_f32(&mut cache.keys),
            read_mut_f32(&mut cache.values),
        ) {
            (Ok(k), Ok(v)) => (k, v),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let sizes = match (
            usize_of(g.heads()),
            usize_of(g.kv_heads()),
            usize_of(g.head_dim()),
            usize_of(g.rotary_dim()),
            usize_of(position),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) | (_, _, _, Err(e), _) => {
                return Err(e);
            }
            (_, _, _, _, Err(e)) => return Err(e),
        };
        let dims = AttentionDims {
            heads: sizes.0,
            kv_heads: sizes.1,
            head_dim: sizes.2,
            rotary_dim: sizes.3,
            epsilon: g.epsilon(),
            rope_base: g.rope_base(),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::GroupedAttention;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = attend_token(
            dims,
            &activations.0,
            &activations.1,
            &activations.2,
            &norm_weights.0,
            &norm_weights.1,
            sizes.4,
            &mut keys,
            &mut values,
            rounding(g.precision()),
        );
        for (view, rows) in [(&mut cache.keys, &keys), (&mut cache.values, &values)] {
            match write_f32(view, rows) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        match write_f32(&mut output, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}
