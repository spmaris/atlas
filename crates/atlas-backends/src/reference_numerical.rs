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
        g: crate::PackedF4Geometry,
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
        g: crate::BlockScaledFp8Geometry,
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
                let low = block * 128;
                let high = (low + 128).min(columns);
                let mut partial = 0_f32;
                for k in low..high {
                    partial +=
                        f32_at(x, k) * crate::block_scaled_fp8::decode_e4m3(w[row * columns + k]);
                }
                let scale = crate::packed_f4::decode_ue8m0(s[(row / 128) * scale_columns + block]);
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

impl crate::PackedF4ExecutionBackend for ReferenceDeviceMemory {
    fn execute_packed_f4_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::PackedF4Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &weights, &scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.packed_f4_to_f32(&input, None, &weights, &scales, g, &mut output)
    }
    fn execute_packed_f4_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::PackedF4Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_with_activation_scales(
            self.device.id(),
            &input,
            &activation_scales,
            activation_block,
            &weights,
            &scales,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.packed_f4_to_f32(
            &input,
            Some((&activation_scales, activation_block)),
            &weights,
            &scales,
            g,
            &mut output,
        )
    }
    fn synchronize_packed_f4(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::PackedF4)
    }
}

impl crate::BlockScaledFp8LinearBackend for ReferenceDeviceMemory {
    fn execute_block_scaled_fp8_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::BlockScaledFp8Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &weights, &scales, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.block_scaled_fp8_to_f32(&input, None, &weights, &scales, g, &mut output)
    }
    fn execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::BlockScaledFp8Geometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_with_activation_scales(
            self.device.id(),
            &input,
            &activation_scales,
            &weights,
            &scales,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        self.block_scaled_fp8_to_f32(
            &input,
            Some(&activation_scales),
            &weights,
            &scales,
            g,
            &mut output,
        )
    }
    fn synchronize_block_scaled_fp8_linear(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::BlockScaledFp8Linear)
    }
}

impl crate::SiluExecutionBackend for ReferenceDeviceMemory {
    fn execute_silu(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Silu,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(Primitive::Silu, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = {
                let v = if scalar > 0. && f32_at(x, i) > scalar {
                    scalar
                } else {
                    f32_at(x, i)
                };
                v / (1. + (-v).exp())
            };
            put(y, i, value);
        }
        self.numerical_finish(Primitive::Silu, Stage::Execute, Some(serial), offset, bytes)
    }
    fn synchronize_silu(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Silu)
    }
}

impl crate::MultiplyExecutionBackend for ReferenceDeviceMemory {
    fn execute_multiply(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Multiply,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match crate::numerical::check_read(
            self.device.id(),
            &right,
            bytes,
            4,
            crate::NumericalOperand::Right,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&right) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Multiply,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = {
                let v = f32_at(r, i);
                let v = if scalar > 0. {
                    v.clamp(-scalar, scalar)
                } else {
                    v
                };
                f32_at(x, i) * v
            };
            put(y, i, value);
        }
        self.numerical_finish(
            Primitive::Multiply,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_multiply(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Multiply)
    }
}

impl crate::ScaleExecutionBackend for ReferenceDeviceMemory {
    fn execute_scale(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::expert::validate(
            self.device.id(),
            &input,
            features,
            scalar,
            Primitive::Scale,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };

        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Scale,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let value = { f32_at(x, i) * scalar };
            put(y, i, value);
        }
        self.numerical_finish(
            Primitive::Scale,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_scale(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Scale)
    }
}

use crate::{
    NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive, RotaryParameters,
};

fn source<'a>(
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
        let counter = &mut self.numerical_calls[primitive.index()][operation.index()];
        *counter = match counter.checked_add(1) {
            Some(v) => v,
            None => return Err(BackendError::NumericalCallCounterOverflow),
        };
        let call = *counter;
        if self.faults.numerical[primitive.index()][operation.index()] == Some(call) {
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
    fn numerical_sync(&mut self, primitive: Primitive) -> Result<(), BackendError> {
        match self.numerical_begin(primitive, Stage::Synchronize, None, 0, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Synchronize, None, 0, 0)
    }
}

impl crate::RmsNormalizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::normalization::validate(
            self.device.id(),
            &input,
            &weights,
            features,
            dtype,
            epsilon,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::RmsNormalization,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // Sequential partial sums inside 128-element blocks, then the block
        // partials added in ascending order: the same documented order as every
        // other long dot product and as the independent oracle.
        let mut sum = 0_f32;
        for low in (0..n).step_by(128) {
            let mut partial = 0_f32;
            for i in low..(low + 128).min(n) {
                let v = f32_at(x, i);
                partial += v * v;
            }
            sum += partial;
        }
        let scale = 1. / (sum / features as f32 + epsilon).sqrt();
        for i in 0..n {
            let weight = if dtype == StoredDType::F32 {
                f32_at(w, i)
            } else {
                f32::from_bits(u32::from(u16::from_le_bytes([w[i * 2], w[i * 2 + 1]])) << 16)
            };
            put(y, i, f32_at(x, i) * scale * weight);
        }
        self.numerical_finish(
            Primitive::RmsNormalization,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_rms_normalization(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::RmsNormalization)
    }
}
impl crate::RotaryExecutionBackend for ReferenceDeviceMemory {
    fn execute_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        p: RotaryParameters,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::rotary::validate(self.device.id(), &input, p, &output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(p.features()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let width = match device_length_to_usize(p.head_dimension()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Rotary,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            let column = i % width;
            if (column as u64) < p.rotary_dimensions() {
                let pair = column / 2 * 2;
                let angle = p.position() as f32
                    * p.base()
                        .powf(-(pair as f32) / (p.rotary_dimensions() as f32));
                let (s, c) = angle.sin_cos();
                let first = i - column + pair;
                let a = f32_at(x, first);
                let b = f32_at(x, first + 1);
                put(
                    y,
                    i,
                    if column.is_multiple_of(2) {
                        a * c - b * s
                    } else {
                        a * s + b * c
                    },
                );
            } else {
                put(y, i, f32_at(x, i));
            }
        }
        self.numerical_finish(
            Primitive::Rotary,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_rotary(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Rotary)
    }
}
impl crate::SingleTokenAttentionExecutionBackend for ReferenceDeviceMemory {
    fn execute_single_token_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        key: DeviceAllocationView<'_, Self::Allocation>,
        value: DeviceAllocationView<'_, Self::Allocation>,
        heads: u64,
        width: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::attention::validate(
            self.device.id(),
            &query,
            &key,
            &value,
            heads,
            width,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let q = match source(&query) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match source(&key) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let v = match source(&value) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let h = match device_length_to_usize(heads) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let d = match device_length_to_usize(width) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::SingleTokenAttention,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for head in 0..h {
            let mut score = 0_f32;
            for c in 0..d {
                score += f32_at(q, head * d + c) * f32_at(k, head * d + c);
            }
            score /= (width as f32).sqrt();
            let maximum = score;
            let numerator = (score - maximum).exp();
            let denominator = numerator;
            let weight = numerator / denominator;
            for c in 0..d {
                put(y, head * d + c, weight * f32_at(v, head * d + c));
            }
        }
        self.numerical_finish(
            Primitive::SingleTokenAttention,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_attention(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::SingleTokenAttention)
    }
}
impl crate::ResidualExecutionBackend for ReferenceDeviceMemory {
    fn execute_residual_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match crate::elementwise::validate(
            self.device.id(),
            &left,
            &right,
            features,
            &output,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let l = match source(&left) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&right) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let n = match device_length_to_usize(features) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let serial = output.allocation_mut().serial;
        match self.numerical_begin(
            Primitive::Residual,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in 0..n {
            put(y, i, f32_at(l, i) + f32_at(r, i));
        }
        self.numerical_finish(
            Primitive::Residual,
            Stage::Execute,
            Some(serial),
            offset,
            bytes,
        )
    }
    fn synchronize_residual(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Residual)
    }
}

fn f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn put_all(bytes: &mut [u8], values: &[f32]) {
    for (index, value) in values.iter().enumerate() {
        put(bytes, index, *value);
    }
}

impl crate::HyperConnectionExecutionBackend for ReferenceDeviceMemory {
    fn execute_hyper_connection_coefficients(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_scale: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::HyperConnectionGeometry,
        mut coefficients: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_coefficients(
            self.device.id(),
            &streams,
            &hc_fn,
            &hc_base,
            &hc_scale,
            &coefficients,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let w = match source(&hc_fn) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let b = match source(&hc_base) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let s = match source(&hc_scale) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = coefficients.allocation_mut().serial;
        let offset = coefficients.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            Some(serial),
            offset,
            g.coefficient_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let c = crate::hyper_connection::reference_coefficients(g, &x, &w, &b, &s);
        match destination(&mut coefficients) {
            Ok(bytes) => put_all(bytes, &c),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            Some(serial),
            offset,
            g.coefficient_bytes(),
        )
    }
    fn synchronize_hyper_connection_coefficients(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::HyperConnectionCoefficients)
    }

    fn execute_hyper_connection_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::HyperConnectionGeometry,
        mut mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_mix(self.device.id(), &streams, &coefficients, &mixed) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = mixed.allocation_mut().serial;
        let offset = mixed.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionMix,
            Stage::Execute,
            Some(serial),
            offset,
            g.hidden_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_mix(g, &x, &c);
        match destination(&mut mixed) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionMix,
            Stage::Execute,
            Some(serial),
            offset,
            g.hidden_bytes(),
        )
    }
    fn synchronize_hyper_connection_mix(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::HyperConnectionMix)
    }

    fn execute_hyper_connection_post(
        &mut self,
        sublayer: DeviceAllocationView<'_, Self::Allocation>,
        residual: DeviceAllocationView<'_, Self::Allocation>,
        coefficients: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::HyperConnectionGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate_post(
            self.device.id(),
            &sublayer,
            &residual,
            &coefficients,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&sublayer) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let old = match source(&residual) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionPost,
            Stage::Execute,
            Some(serial),
            offset,
            g.stream_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_post(g, &x, &old, &c);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionPost,
            Stage::Execute,
            Some(serial),
            offset,
            g.stream_bytes(),
        )
    }
    fn synchronize_hyper_connection_post(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::HyperConnectionPost)
    }

    fn execute_hyper_connection_head(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_fn: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_base: DeviceAllocationView<'_, Self::Allocation>,
        hc_head_scale: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::StreamCollapseGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(
            self.device.id(),
            &streams,
            &hc_head_fn,
            &hc_head_base,
            &hc_head_scale,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&streams) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let w = match source(&hc_head_fn) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let b = match source(&hc_head_base) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let s = match source(&hc_head_scale) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::HyperConnectionHead,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::hyper_connection::reference_head(g, &x, &w, &b, &s);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::HyperConnectionHead,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
    fn synchronize_hyper_connection_head(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::HyperConnectionHead)
    }
}

impl crate::UnweightedRmsNormalizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_unweighted_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::UnweightedRmsGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::UnweightedRmsNormalization,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::latent_attention::reference_unweighted_rms(g, &x);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::UnweightedRmsNormalization,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        )
    }
    fn synchronize_unweighted_rms_normalization(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::UnweightedRmsNormalization)
    }
}

impl crate::TailRotaryExecutionBackend for ReferenceDeviceMemory {
    fn execute_tail_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::TailRotaryGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::TailRotary,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::latent_attention::reference_tail_rotary(&g, &x);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::TailRotary,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        )
    }
    fn synchronize_tail_rotary(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::TailRotary)
    }
}

impl crate::SinkAttentionExecutionBackend for ReferenceDeviceMemory {
    fn execute_sink_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        keys: DeviceAllocationView<'_, Self::Allocation>,
        sinks: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::SinkAttentionGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &query, &keys, &sinks, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let q = match source(&query) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let k = match source(&keys) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let s = match source(&sinks) {
            Ok(bytes) => {
                if g.sink_dtype() == StoredDType::Bf16 {
                    bytes
                        .chunks_exact(2)
                        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                        .collect()
                } else {
                    f32_vec(bytes)
                }
            }
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::SinkAttention,
            Stage::Execute,
            Some(serial),
            offset,
            g.query_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::latent_attention::reference_sink_attention(g, &q, &k, &s);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::SinkAttention,
            Stage::Execute,
            Some(serial),
            offset,
            g.query_bytes(),
        )
    }
    fn synchronize_sink_attention(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::SinkAttention)
    }
}

impl crate::ActivationQuantizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_activation_quantization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: crate::ActivationQuantizationGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &input, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => f32_vec(v),
            Err(e) => return Err(e),
        };
        let block = match device_length_to_usize(g.block()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::ActivationQuantization,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::quantization::reference_activation_quantization(&x, block);
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::ActivationQuantization,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
    fn synchronize_activation_quantization(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::ActivationQuantization)
    }
}

impl crate::KvFakeQuantizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_kv_fake_quantization(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: crate::KvFakeQuantizationGeometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &span) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let block = match device_length_to_usize(g.block()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = span.allocation_mut().serial;
        let offset = span.offset();
        match self.numerical_begin(
            Primitive::KvFakeQuantization,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match destination(&mut span) {
            Ok(bytes) => {
                let y = crate::quantization::reference_fake_quantization(&f32_vec(bytes), block);
                put_all(bytes, &y);
            }
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::KvFakeQuantization,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        )
    }
    fn synchronize_kv_fake_quantization(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::KvFakeQuantization)
    }
}

impl crate::Bf16RoundingExecutionBackend for ReferenceDeviceMemory {
    fn execute_bf16_rounding(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: crate::Bf16RoundingGeometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &span) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let serial = span.allocation_mut().serial;
        let offset = span.offset();
        match self.numerical_begin(
            Primitive::Bf16Rounding,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match destination(&mut span) {
            Ok(bytes) => {
                for index in 0..bytes.len() / 4 {
                    let rounded = crate::quantization::bf16_round(f32_at(bytes, index));
                    put(bytes, index, rounded);
                }
            }
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::Bf16Rounding,
            Stage::Execute,
            Some(serial),
            offset,
            g.bytes(),
        )
    }
    fn synchronize_bf16_rounding(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::Bf16Rounding)
    }
}
