use super::*;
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
        let mut sum = 0_f32;
        for i in 0..n {
            let v = f32_at(x, i);
            sum += v * v;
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
