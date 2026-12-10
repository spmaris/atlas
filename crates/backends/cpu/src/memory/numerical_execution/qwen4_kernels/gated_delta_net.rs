use super::*;
use crate::qwen4::{GdnDims, GdnParams, GdnState, gated_delta_net_token};

impl GatedDeltaNetExecutionBackend for ReferenceDeviceMemory {
    fn execute_gated_delta_net(
        &mut self,
        inputs: GatedDeltaNetInputs<'_, Self::Allocation>,
        weights: GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        mut state: GatedDeltaNetState<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_gated_delta_net(
            self.device.id(),
            &inputs,
            &weights,
            &g,
            &state,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let dtype = g.weight_dtype();
        let activations = match (
            read_f32(&inputs.qkv),
            read_f32(&inputs.z),
            read_f32(&inputs.beta),
            read_f32(&inputs.alpha),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let parameters = match (
            read_f32_weights(&weights.conv, dtype),
            read_f32_weights(&weights.a_log, dtype),
            read_f32_weights(&weights.dt_bias, dtype),
            read_f32_weights(&weights.norm, dtype),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let (mut conv_tail, mut recurrent) = match (
            read_mut_f32(&mut state.conv),
            read_mut_f32(&mut state.recurrent),
        ) {
            (Ok(c), Ok(r)) => (c, r),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let sizes = match (
            usize_of(g.key_heads()),
            usize_of(g.value_heads()),
            usize_of(g.key_dim()),
            usize_of(g.value_dim()),
            usize_of(g.conv_kernel()),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => (a, b, c, d, e),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), ..) | (_, _, _, Err(e), _) => {
                return Err(e);
            }
            (_, _, _, _, Err(e)) => return Err(e),
        };
        let dims = GdnDims {
            key_heads: sizes.0,
            value_heads: sizes.1,
            key_dim: sizes.2,
            value_dim: sizes.3,
            conv_kernel: sizes.4,
            l2_epsilon: g.l2_epsilon(),
            norm_epsilon: g.norm_epsilon(),
        };
        let params = GdnParams {
            qkv: &activations.0,
            z: &activations.1,
            beta: &activations.2,
            alpha: &activations.3,
            conv: &parameters.0,
            a_log: &parameters.1,
            dt_bias: &parameters.2,
            norm: &parameters.3,
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::GatedDeltaNet;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = gated_delta_net_token(
            dims,
            &params,
            GdnState {
                conv: &mut conv_tail,
                recurrent: &mut recurrent,
            },
            rounding(g.precision()),
        );
        for (view, values) in [
            (&mut state.conv, &conv_tail),
            (&mut state.recurrent, &recurrent),
        ] {
            match write_f32(view, values) {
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
