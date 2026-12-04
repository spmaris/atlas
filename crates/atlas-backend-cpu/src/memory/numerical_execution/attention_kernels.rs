use super::*;
use atlas_backend::RotaryParameters;
use atlas_backend::implementer::{attention, elementwise, normalization, rotary};

impl RmsNormalizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match normalization::validate(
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
}
impl RotaryExecutionBackend for ReferenceDeviceMemory {
    fn execute_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        p: RotaryParameters,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match rotary::validate(self.device.id(), &input, p, &output) {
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
}
impl SingleTokenAttentionExecutionBackend for ReferenceDeviceMemory {
    fn execute_single_token_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        key: DeviceAllocationView<'_, Self::Allocation>,
        value: DeviceAllocationView<'_, Self::Allocation>,
        heads: u64,
        width: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match attention::validate(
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
}
impl ResidualExecutionBackend for ReferenceDeviceMemory {
    fn execute_residual_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match elementwise::validate(self.device.id(), &left, &right, features, &output)
        {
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
}
