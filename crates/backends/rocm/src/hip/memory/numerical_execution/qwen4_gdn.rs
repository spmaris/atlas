use super::*;
use atlas_backend::implementer::qwen4::validate_gated_delta_net;

impl GatedDeltaNetExecutionBackend for RocmDeviceMemory {
    fn execute_gated_delta_net(
        &mut self,
        inputs: GatedDeltaNetInputs<'_, Self::Allocation>,
        weights: GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        mut state: GatedDeltaNetState<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_gated_delta_net(self.device.id(), &inputs, &weights, &g, &state, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let activations = match (
            source(&inputs.qkv),
            source(&inputs.z),
            source(&inputs.beta),
            source(&inputs.alpha),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let parameters = match (
            source(&weights.conv),
            source(&weights.a_log),
            source(&weights.dt_bias),
            source(&weights.norm),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let (conv_offset, recurrent_offset, output_offset) = (
            state.conv.offset(),
            state.recurrent.offset(),
            output.offset(),
        );
        let targets = match (
            destination(&mut state.conv),
            destination(&mut state.recurrent),
            destination(&mut output),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let query_scale = (g.key_dim() as f64).powf(-0.5) as f32;
        // SAFETY: validated geometry proves every activation, parameter, state and
        // output span on the bound device; the conv tail, recurrent state and output
        // are unique exclusive borrows updated in place. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_gated_delta_net_v1(
                activations.0,
                inputs.qkv.offset(),
                activations.1,
                inputs.z.offset(),
                activations.2,
                inputs.beta.offset(),
                activations.3,
                inputs.alpha.offset(),
                parameters.0,
                weights.conv.offset(),
                parameters.1,
                weights.a_log.offset(),
                parameters.2,
                weights.dt_bias.offset(),
                parameters.3,
                weights.norm.offset(),
                g.key_heads(),
                g.value_heads(),
                g.key_dim(),
                g.value_dim(),
                g.conv_kernel(),
                g.l2_epsilon(),
                g.norm_epsilon(),
                query_scale,
                if g.weight_dtype() == StoredDType::F32 {
                    1
                } else {
                    2
                },
                u32::from(numerical::rounds_to_bf16(g.precision())),
                targets.0,
                conv_offset,
                targets.1,
                recurrent_offset,
                targets.2,
                output_offset,
            )
        };
        status(Primitive::GatedDeltaNet, Stage::Execute, value)
    }
}
