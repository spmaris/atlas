use super::*;
use atlas_backend::{PackedExpertViews, PackedMatrixViews};

fn raw_matrix(
    matrix: &PackedMatrixViews<'_, RocmAllocation>,
) -> Result<ffi::PackedMatrixV1, BackendError> {
    match (
        source(&matrix.codes),
        source(&matrix.block_scales),
        source(&matrix.tensor_scale),
    ) {
        (Ok(codes), Ok(scales), Ok(tensor_scale)) => Ok(ffi::PackedMatrixV1 {
            codes,
            codes_offset: matrix.codes.offset(),
            scales,
            scales_offset: matrix.block_scales.offset(),
            tensor_scale,
            tensor_scale_offset: matrix.tensor_scale.offset(),
        }),
        (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => Err(e),
    }
}

impl PackedRoutedExpertsBackend for RocmDeviceMemory {
    fn execute_packed_routed_experts(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        router_weights: &[f32],
        hidden: u64,
        intermediate: u64,
        precision: atlas_core::ActivationPrecision,
        mut activation: DeviceAllocationViewMut<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_packed_routed_experts(
            self.device.id(),
            &input,
            experts,
            router_weights,
            hidden,
            intermediate,
            &activation,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let mut raw = Vec::with_capacity(experts.len());
        for expert in experts {
            match (raw_matrix(&expert.gate_up), raw_matrix(&expert.down)) {
                (Ok(gate_up), Ok(down)) => raw.push(ffi::PackedExpertV1 { gate_up, down }),
                (Err(e), _) | (_, Err(e)) => return Err(e),
            }
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (activation_offset, output_offset) = (activation.offset(), output.offset());
        let (a, y) = match (destination(&mut activation), destination(&mut output)) {
            (Ok(a), Ok(y)) => (a, y),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 input, every expert's code, scale and
        // tensor-scale span, the activation scratch and the F32 output on the bound device; the
        // expert table and weights outlive the call (the launch copies them into its arguments);
        // activation and output are distinct exclusive borrows and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_packed_routed_experts_v1(
                x,
                input.offset(),
                raw.as_ptr(),
                router_weights.as_ptr(),
                raw.len() as u32,
                hidden,
                intermediate,
                u32::from(atlas_backend::implementer::numerical::rounds_to_bf16(
                    precision,
                )),
                a,
                activation_offset,
                y,
                output_offset,
            )
        };
        status(Primitive::PackedRoutedExperts, Stage::Execute, value)
    }
}
