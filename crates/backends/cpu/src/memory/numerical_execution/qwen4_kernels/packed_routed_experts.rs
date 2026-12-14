use super::*;
use crate::qwen4::{e2m1_matvec, glu, weighted_accumulate};

impl PackedRoutedExpertsBackend for ReferenceDeviceMemory {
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
        match qwen4::validate_packed_routed_experts(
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
        let x = match read_f32(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (rows, inter) = match (usize_of(hidden), usize_of(intermediate)) {
            (Ok(h), Ok(i)) => (h, i),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let round = rounding(precision);
        let mut acc = vec![0.0_f32; rows];
        let mut acts: Vec<f32> = Vec::with_capacity(inter * experts.len());
        for (expert, weight) in experts.iter().zip(router_weights) {
            let gate_up = match (
                source(&expert.gate_up.codes),
                source(&expert.gate_up.block_scales),
                read_f32(&expert.gate_up.tensor_scale),
            ) {
                (Ok(c), Ok(s), Ok(t)) => (c, s, t[0]),
                (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => return Err(e),
            };
            let down = match (
                source(&expert.down.codes),
                source(&expert.down.block_scales),
                read_f32(&expert.down.tensor_scale),
            ) {
                (Ok(c), Ok(s), Ok(t)) => (c, s, t[0]),
                (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => return Err(e),
            };
            let y = e2m1_matvec(gate_up.0, gate_up.1, gate_up.2, &x, 2 * inter, rows, round);
            let act = glu(&y[..inter], &y[inter..], round);
            let c = e2m1_matvec(down.0, down.1, down.2, &act, rows, inter, round);
            acc = weighted_accumulate(&acc, &c, *weight, round);
            acts.extend_from_slice(&act);
        }
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = hidden * 4;
        let primitive = Primitive::PackedRoutedExperts;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match write_f32(&mut activation, &acts) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match write_f32(&mut output, &acc) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}

impl atlas_backend::Qwen4RowsBackend for ReferenceDeviceMemory {}
