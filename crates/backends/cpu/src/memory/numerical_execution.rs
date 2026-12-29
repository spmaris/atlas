use super::*;

type ActivationScaleSpan<'a, 'b> = (&'a DeviceAllocationView<'b, ReferenceAllocation>, u64);

impl ReferenceDeviceMemory {
    /// Shared body of both packed-FP4 entry points. With activation scales the
    /// block partial is multiplied by the activation scale and then by the
    /// weight scale, left to right.
    fn packed_f4_to_f32(
        &mut self,
        input: &DeviceAllocationView<'_, ReferenceAllocation>,
        activation: Option<ActivationScaleSpan<'_, '_>>,
        weights: &DeviceAllocationView<'_, ReferenceAllocation>,
        scales: &DeviceAllocationView<'_, ReferenceAllocation>,
        g: PackedF4Geometry,
        output: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError> {
        let x = match source(input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let activation_scales = match activation {
            Some((view, block)) => match source(view) {
                Ok(v) => Some((v, block as usize)),
                Err(e) => return Err(e),
            },
            None => None,
        };
        let columns = match device_length_to_usize(g.columns()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let rows = match device_length_to_usize(g.rows()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let blocks = columns.div_ceil(32);
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::PackedF4,
            Stage::Execute,
            Some(serial),
            offset,
            g.rows() * 4,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // Per row: each 32-column scale block is summed from zero over the
        // unscaled E2M1 values in ascending column order, multiplied by its E8M0
        // scale, then added to the row accumulator, blocks ascending.
        for row in 0..rows {
            let mut accumulator = 0_f32;
            for block in 0..blocks {
                let mut partial = 0_f32;
                for c in block * 32..(block * 32 + 32).min(columns) {
                    let byte = w[row * (columns / 2) + c / 2];
                    let nibble = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
                    partial += f32_at(x, c) * crate::packed_f4::decode_e2m1(nibble);
                }
                let weight_scale = crate::packed_f4::decode_ue8m0(s[row * blocks + block]);
                accumulator += match activation_scales {
                    Some((scales, activation_block)) => {
                        let activation_scale = f32_at(scales, block * 32 / activation_block);
                        partial * activation_scale * weight_scale
                    }
                    None => partial * weight_scale,
                };
            }
            put(y, row, accumulator);
        }
        self.numerical_finish(
            Primitive::PackedF4,
            Stage::Execute,
            Some(serial),
            offset,
            g.rows() * 4,
        )
    }

    /// Shared body of both block-scaled FP8 entry points. With activation scales
    /// the block partial is multiplied by `activation_scale * weight_scale`.
    fn block_scaled_fp8_to_f32(
        &mut self,
        input: &DeviceAllocationView<'_, ReferenceAllocation>,
        activation_scales: Option<&DeviceAllocationView<'_, ReferenceAllocation>>,
        weights: &DeviceAllocationView<'_, ReferenceAllocation>,
        scales: &DeviceAllocationView<'_, ReferenceAllocation>,
        g: BlockScaledFp8Geometry,
        output: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError> {
        let x = match source(input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let activation = match activation_scales {
            Some(view) => match source(view) {
                Ok(v) => Some(v),
                Err(e) => return Err(e),
            },
            None => None,
        };
        let columns = match device_length_to_usize(g.in_features()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let rows = match device_length_to_usize(g.out_features()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let scale_columns = match device_length_to_usize(g.scale_columns()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let edge = g.block_edge().get() as usize;
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::BlockScaledFp8Linear,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for row in 0..rows {
            let mut accumulator = 0_f32;
            for block in 0..scale_columns {
                let low = block * edge;
                let high = (low + edge).min(columns);
                let mut partial = 0_f32;
                for k in low..high {
                    partial +=
                        f32_at(x, k) * crate::block_scaled_fp8::decode_e4m3(w[row * columns + k]);
                }
                let scale = crate::packed_f4::decode_ue8m0(s[(row / edge) * scale_columns + block]);
                accumulator += match activation {
                    Some(activation) => partial * (f32_at(activation, block) * scale),
                    None => partial * scale,
                };
            }
            put(y, row, accumulator);
        }
        self.numerical_finish(
            Primitive::BlockScaledFp8Linear,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
}

mod attention_kernels;
mod cache_operations;
mod expert_kernels;
mod hyper_connection;
mod qwen4_kernels;
mod row_accumulation;
mod tail_kernels;
use atlas_backend::implementer::expert;
use atlas_backend::{NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive};

/// The bytes of a view of device memory; pinned host rows are refused.
fn source<'a>(
    view: &'a DeviceAllocationView<'_, ReferenceAllocation>,
) -> Result<&'a [u8], BackendError> {
    match view.allocation().require_device() {
        Ok(()) => rows_source(view),
        Err(e) => Err(e),
    }
}
/// The bytes of a view in either placement, for the operands that may be pinned
/// host rows.
fn rows_source<'a>(
    view: &'a DeviceAllocationView<'_, ReferenceAllocation>,
) -> Result<&'a [u8], BackendError> {
    let resource = match view.allocation().resource.as_ref() {
        Some(v) => v,
        None => {
            return Err(BackendError::AllocationAlreadyReleased {
                device: view.device_id(),
            });
        }
    };
    let start = match device_length_to_usize(view.offset()) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let end = match device_length_to_usize(view.offset() + view.length()) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    Ok(&resource[start..end])
}
fn destination<'a>(
    view: &'a mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<&'a mut [u8], BackendError> {
    match view.allocation_mut().require_device() {
        Ok(()) => rows_destination(view),
        Err(e) => Err(e),
    }
}
/// `rows_source` for a written operand.
fn rows_destination<'a>(
    view: &'a mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<&'a mut [u8], BackendError> {
    let start = match device_length_to_usize(view.offset()) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let end = match device_length_to_usize(view.offset() + view.length()) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let device = view.device_id();
    let resource = match view.allocation_mut().resource.as_mut() {
        Some(v) => v,
        None => return Err(BackendError::AllocationAlreadyReleased { device }),
    };
    Ok(&mut resource[start..end])
}
fn f32_at(bytes: &[u8], index: usize) -> f32 {
    let i = index * 4;
    f32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}
fn put(bytes: &mut [u8], index: usize, value: f32) {
    bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
}

impl ReferenceDeviceMemory {
    fn numerical_begin(
        &mut self,
        primitive: Primitive,
        operation: Stage,
        serial: Option<AllocationSerial>,
        offset: u64,
        byte_len: u64,
    ) -> Result<(), BackendError> {
        let counter = &mut self.numerical_calls[primitive.index()];
        *counter = match counter.checked_add(1) {
            Some(v) => v,
            None => return Err(BackendError::NumericalCallCounterOverflow),
        };
        let call = *counter;
        if self.faults.numerical[primitive.index()] == Some(call) {
            match record_execution(
                &self.journal,
                ReferenceEvent {
                    operation: ReferenceOperation::Numerical {
                        primitive,
                        operation,
                    },
                    allocation: serial,
                    offset,
                    byte_len,
                    outcome: DeviceMemoryOutcome::Failed,
                    release_kind: None,
                },
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            return Err(BackendError::ReferenceNumericalFault {
                primitive,
                operation,
                call,
            });
        }
        Ok(())
    }
    fn numerical_finish(
        &self,
        primitive: Primitive,
        operation: Stage,
        serial: Option<AllocationSerial>,
        offset: u64,
        byte_len: u64,
    ) -> Result<(), BackendError> {
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::Numerical {
                    primitive,
                    operation,
                },
                allocation: serial,
                offset,
                byte_len,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }
}

fn f32_vec(bytes: &[u8]) -> Vec<f32> {
    let (chunks, _) = bytes.as_chunks::<4>();
    chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn put_all(bytes: &mut [u8], values: &[f32]) {
    for (index, value) in values.iter().enumerate() {
        put(bytes, index, *value);
    }
}
