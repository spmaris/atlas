impl crate::PackedF4ExecutionBackend for RocmDeviceMemory {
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
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: checked row-major geometry proves packed/scale offsets fit;
        // exact live spans cover every load/store on the bound device. Read-only
        // borrows and unique staged output remain owned through explicit sync.
        let value = unsafe {
            ffi::atlas_hip_packed_f4_v1(
                x,
                input.offset(),
                w,
                weights.offset(),
                s,
                scales.offset(),
                g.columns(),
                g.rows(),
                y,
                offset,
            )
        };
        status(Primitive::PackedF4, Stage::Execute, value)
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
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let a = match source(&activation_scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: checked row-major geometry proves packed, scale and activation
        // scale offsets fit; exact live spans cover every load/store on the bound
        // device. Read-only borrows and unique staged output remain owned through
        // explicit sync.
        let value = unsafe {
            ffi::atlas_hip_packed_f4_scaled_v1(
                x,
                input.offset(),
                a,
                activation_scales.offset(),
                activation_block,
                w,
                weights.offset(),
                s,
                scales.offset(),
                g.columns(),
                g.rows(),
                y,
                offset,
            )
        };
        status(Primitive::PackedF4, Stage::Execute, value)
    }
    fn synchronize_packed_f4(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::PackedF4)
    }
}

impl crate::BlockScaledFp8LinearBackend for RocmDeviceMemory {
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
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: checked geometry proves the weight and scale element counts
        // and exact live spans cover every load/store on the bound device.
        // Read-only borrows and the unique staged output remain owned through
        // explicit synchronization.
        let value = unsafe {
            ffi::atlas_hip_block_scaled_fp8_linear_v1(
                x,
                input.offset(),
                w,
                weights.offset(),
                s,
                scales.offset(),
                g.in_features(),
                g.out_features(),
                y,
                offset,
            )
        };
        status(Primitive::BlockScaledFp8Linear, Stage::Execute, value)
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
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let a = match source(&activation_scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&scales) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: checked geometry proves the weight, scale and activation scale
        // element counts and exact live spans cover every load/store on the bound
        // device. Read-only borrows and the unique staged output remain owned
        // through explicit synchronization.
        let value = unsafe {
            ffi::atlas_hip_block_scaled_fp8_linear_scaled_v1(
                x,
                input.offset(),
                a,
                activation_scales.offset(),
                w,
                weights.offset(),
                s,
                scales.offset(),
                g.in_features(),
                g.out_features(),
                y,
                offset,
            )
        };
        status(Primitive::BlockScaledFp8Linear, Stage::Execute, value)
    }
    fn synchronize_block_scaled_fp8_linear(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::BlockScaledFp8Linear)
    }
}

impl crate::SiluExecutionBackend for RocmDeviceMemory {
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
        let _validated_bytes = bytes;
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = x;
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: exact aligned same-device spans and live borrowed allocations bound
        // every native access; output is uniquely borrowed. Runtime synchronizes before
        // publication/release. Unary stages supply the validated input as unused right.
        let value = unsafe {
            ffi::atlas_hip_expert_pointwise_v1(
                0,
                x,
                input.offset(),
                r,
                input.offset(),
                features,
                scalar,
                y,
                offset,
            )
        };
        status(Primitive::Silu, Stage::Execute, value)
    }
    fn synchronize_silu(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Silu)
    }
}

impl crate::MultiplyExecutionBackend for RocmDeviceMemory {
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
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: exact aligned same-device spans and live borrowed allocations bound
        // every native access; output is uniquely borrowed. Runtime synchronizes before
        // publication/release. Unary stages supply the validated input as unused right.
        let value = unsafe {
            ffi::atlas_hip_expert_pointwise_v1(
                1,
                x,
                input.offset(),
                r,
                right.offset(),
                features,
                scalar,
                y,
                offset,
            )
        };
        status(Primitive::Multiply, Stage::Execute, value)
    }
    fn synchronize_multiply(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Multiply)
    }
}

impl crate::ScaleExecutionBackend for RocmDeviceMemory {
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
        let _validated_bytes = bytes;
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = x;
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        // SAFETY: exact aligned same-device spans and live borrowed allocations bound
        // every native access; output is uniquely borrowed. Runtime synchronizes before
        // publication/release. Unary stages supply the validated input as unused right.
        let value = unsafe {
            ffi::atlas_hip_expert_pointwise_v1(
                2,
                x,
                input.offset(),
                r,
                input.offset(),
                features,
                scalar,
                y,
                offset,
            )
        };
        status(Primitive::Scale, Stage::Execute, value)
    }
    fn synchronize_scale(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Scale)
    }
}

use super::*;
use crate::rocm::ffi;
use crate::{
    NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive, RotaryParameters,
};
fn status(primitive: Primitive, operation: Stage, value: i32) -> Result<(), BackendError> {
    if value == 0 {
        return Ok(());
    }
    let (name, message) = hip_error_text(value);
    Err(BackendError::HipNumericalStatus {
        primitive,
        operation,
        status: value,
        name,
        message,
    })
}
fn source(view: &DeviceAllocationView<'_, RocmAllocation>) -> Result<*const c_void, BackendError> {
    match view.allocation().resource.as_ref() {
        Some(v) => Ok(v.pointer),
        None => Err(BackendError::AllocationAlreadyReleased {
            device: view.device_id(),
        }),
    }
}
fn destination(
    view: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
) -> Result<*mut c_void, BackendError> {
    let device = view.device_id();
    match view.allocation_mut().resource.as_ref() {
        Some(v) => Ok(v.pointer),
        None => Err(BackendError::AllocationAlreadyReleased { device }),
    }
}
impl RocmDeviceMemory {
    fn synchronize_numerical(&mut self, primitive: Primitive) -> Result<(), BackendError> {
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: pointer-free ABI synchronizes the explicitly bound device.
        let value = unsafe { ffi::atlas_hip_synchronize_numerical_v1() };
        status(primitive, Stage::Synchronize, value)
    }
}
impl crate::RmsNormalizationExecutionBackend for RocmDeviceMemory {
    fn execute_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match crate::normalization::validate(
            self.device.id(),
            &input,
            &weights,
            features,
            dtype,
            epsilon,
            &output,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&weights) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated exact aligned spans, live resources and matching device;
        // geometry bounds every native access. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rms_v1(
                x,
                input.offset(),
                w,
                weights.offset(),
                features,
                if dtype == StoredDType::F32 { 1 } else { 2 },
                epsilon,
                y,
                offset,
            )
        };
        status(Primitive::RmsNormalization, Stage::Execute, value)
    }
    fn synchronize_rms_normalization(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::RmsNormalization)
    }
}
impl crate::RotaryExecutionBackend for RocmDeviceMemory {
    fn execute_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        p: RotaryParameters,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match crate::rotary::validate(self.device.id(), &input, p, &output) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry and exact aligned same-device spans prove native
        // bounds. Read-only input and unique output owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_rotary_v1(
                x,
                input.offset(),
                p.heads(),
                p.head_dimension(),
                p.rotary_dimensions(),
                p.base(),
                p.position(),
                y,
                offset,
            )
        };
        status(Primitive::Rotary, Stage::Execute, value)
    }
    fn synchronize_rotary(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Rotary)
    }
}
impl crate::SingleTokenAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_single_token_attention(
        &mut self,
        q: DeviceAllocationView<'_, Self::Allocation>,
        k: DeviceAllocationView<'_, Self::Allocation>,
        v: DeviceAllocationView<'_, Self::Allocation>,
        heads: u64,
        width: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match crate::attention::validate(self.device.id(), &q, &k, &v, heads, width, &output) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let qp = match source(&q) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let kp = match source(&k) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let vp = match source(&v) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: each exact live input/output span covers heads*width F32 values on
        // the bound device. Unique output and immutable input owners outlive sync.
        let value = unsafe {
            ffi::atlas_hip_attention_prefix_v1(
                qp,
                q.offset(),
                kp,
                k.offset(),
                vp,
                v.offset(),
                heads,
                width,
                y,
                offset,
            )
        };
        status(Primitive::SingleTokenAttention, Stage::Execute, value)
    }
    fn synchronize_attention(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::SingleTokenAttention)
    }
}
impl crate::ResidualExecutionBackend for RocmDeviceMemory {
    fn execute_residual_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match crate::elementwise::validate(self.device.id(), &left, &right, features, &output) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        let l = match source(&left) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&right) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated exact F32 spans and device identity bound every access;
        // disjoint Rust borrows keep inputs immutable and staged output unique.
        let value = unsafe {
            ffi::atlas_hip_residual_v1(l, left.offset(), r, right.offset(), features, y, offset)
        };
        status(Primitive::Residual, Stage::Execute, value)
    }
    fn synchronize_residual(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Residual)
    }
}

impl crate::HyperConnectionExecutionBackend for RocmDeviceMemory {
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&hc_fn) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let b = match source(&hc_base) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&hc_scale) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let coefficient_offset = coefficients.offset();
        let c = match destination(&mut coefficients) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves every operand span has exactly the
        // F32 element count the kernel reads or writes; the output is a unique
        // exclusive borrow. Owners survive launch and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_coefficients_v1(
                x,
                streams.offset(),
                w,
                hc_fn.offset(),
                b,
                hc_base.offset(),
                s,
                hc_scale.offset(),
                g.streams(),
                g.hidden(),
                g.sinkhorn_iterations(),
                g.norm_eps(),
                g.hc_eps(),
                c,
                coefficient_offset,
            )
        };
        status(
            Primitive::HyperConnectionCoefficients,
            Stage::Execute,
            value,
        )
    }
    fn synchronize_hyper_connection_coefficients(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::HyperConnectionCoefficients)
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = mixed.offset();
        let y = match destination(&mut mixed) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the output is a unique exclusive borrow. Owners survive launch and
        // explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_mix_v1(
                x,
                streams.offset(),
                c,
                coefficients.offset(),
                g.streams(),
                g.hidden(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionMix, Stage::Execute, value)
    }
    fn synchronize_hyper_connection_mix(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::HyperConnectionMix)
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let r = match source(&residual) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let c = match source(&coefficients) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the staged output is a unique exclusive borrow. Owners survive launch
        // and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_post_v1(
                x,
                sublayer.offset(),
                r,
                residual.offset(),
                c,
                coefficients.offset(),
                g.streams(),
                g.hidden(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionPost, Stage::Execute, value)
    }
    fn synchronize_hyper_connection_post(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::HyperConnectionPost)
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match source(&hc_head_fn) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let b = match source(&hc_head_base) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&hc_head_scale) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact F32 spans for every operand;
        // the staged output is a unique exclusive borrow. Owners survive launch
        // and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_hyper_connection_head_v1(
                x,
                streams.offset(),
                w,
                hc_head_fn.offset(),
                b,
                hc_head_base.offset(),
                s,
                hc_head_scale.offset(),
                g.streams(),
                g.hidden(),
                g.norm_eps(),
                g.hc_eps(),
                y,
                offset,
            )
        };
        status(Primitive::HyperConnectionHead, Stage::Execute, value)
    }
    fn synchronize_hyper_connection_head(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::HyperConnectionHead)
    }
}

impl crate::UnweightedRmsNormalizationExecutionBackend for RocmDeviceMemory {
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact F32 spans for both operands on the
        // bound device; the staged output is a unique exclusive borrow. Owners
        // survive launch and explicit sync.
        let value = unsafe {
            ffi::atlas_hip_unweighted_rms_v1(
                x,
                input.offset(),
                g.rows(),
                g.features(),
                g.epsilon(),
                u32::from(g.bf16_rounding()),
                y,
                offset,
            )
        };
        status(Primitive::UnweightedRmsNormalization, Stage::Execute, value)
    }
    fn synchronize_unweighted_rms_normalization(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::UnweightedRmsNormalization)
    }
}

impl crate::TailRotaryExecutionBackend for RocmDeviceMemory {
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let frequencies = g.frequencies();
        // SAFETY: checked geometry proves exact F32 spans for both operands on the
        // bound device; the staged output is a unique exclusive borrow. The
        // frequency slice holds `pairs` initialized floats and is only read
        // during this call, which copies it into the kernel argument.
        let value = unsafe {
            ffi::atlas_hip_tail_rotary_v1(
                x,
                input.offset(),
                g.rows(),
                g.width(),
                g.rotary_dimensions(),
                frequencies.as_ptr(),
                frequencies.len() as u64,
                g.position(),
                u32::from(g.inverse()),
                y,
                offset,
            )
        };
        status(Primitive::TailRotary, Stage::Execute, value)
    }
    fn synchronize_tail_rotary(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::TailRotary)
    }
}

impl crate::SinkAttentionExecutionBackend for RocmDeviceMemory {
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match source(&keys) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match source(&sinks) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves exact spans for every operand (F32 query
        // and keys, F32 or BF16 sinks, F32 output) on the bound device; the staged
        // output is a unique exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_sink_attention_v1(
                q,
                query.offset(),
                k,
                keys.offset(),
                s,
                sinks.offset(),
                if g.sink_dtype() == StoredDType::Bf16 {
                    2
                } else {
                    1
                },
                g.heads(),
                g.head_dimension(),
                g.keys(),
                g.scale(),
                u32::from(g.bf16_rounding()),
                y,
                offset,
            )
        };
        status(Primitive::SinkAttention, Stage::Execute, value)
    }
    fn synchronize_sink_attention(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::SinkAttention)
    }
}

impl crate::ActivationQuantizationExecutionBackend for RocmDeviceMemory {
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
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let offset = output.offset();
        let y = match destination(&mut output) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves the exact F32 input span and the exact
        // `elements + blocks` F32 output span on the bound device; the staged
        // output is a unique exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_activation_quant_v1(
                x,
                input.offset(),
                g.elements(),
                g.block(),
                y,
                offset,
            )
        };
        status(Primitive::ActivationQuantization, Stage::Execute, value)
    }
    fn synchronize_activation_quantization(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::ActivationQuantization)
    }
}

impl crate::KvFakeQuantizationExecutionBackend for RocmDeviceMemory {
    fn execute_kv_fake_quantization(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: crate::KvFakeQuantizationGeometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &span) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let offset = span.offset();
        let y = match destination(&mut span) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves the exact F32 span on the bound device;
        // the view is a unique exclusive borrow of the staged output. The owner
        // survives launch and sync.
        let value = unsafe { ffi::atlas_hip_kv_fake_quant_v1(y, offset, g.elements(), g.block()) };
        status(Primitive::KvFakeQuantization, Stage::Execute, value)
    }
    fn synchronize_kv_fake_quantization(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::KvFakeQuantization)
    }
}

impl crate::Bf16RoundingExecutionBackend for RocmDeviceMemory {
    fn execute_bf16_rounding(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: crate::Bf16RoundingGeometry,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &span) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let offset = span.offset();
        let y = match destination(&mut span) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: checked geometry proves the exact F32 span on the bound device;
        // the view is a unique exclusive borrow of the staged output. The owner
        // survives launch and sync.
        let value = unsafe { ffi::atlas_hip_bf16_round_v1(y, offset, g.elements()) };
        status(Primitive::Bf16Rounding, Stage::Execute, value)
    }
    fn synchronize_bf16_rounding(&mut self) -> Result<(), BackendError> {
        self.synchronize_numerical(Primitive::Bf16Rounding)
    }
}
