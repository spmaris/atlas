use atlas_backend::implementer::{
    attention, elementwise, expert, normalization, numerical, rotary,
};
use atlas_backend::*;
mod block_scaled_e2m1;
mod cache_operations;
mod expert_kernels;
mod expert_rows;
mod fast_glu;
mod fast_hyper_mix;
mod fast_linear;
mod hyper_connection;
mod packed_routed_experts;
mod qwen4_attention;
mod qwen4_gdn;
mod qwen4_hyper;
mod qwen4_hyper_combine_mix;
mod qwen4_linear;
mod qwen4_linear_group;
mod qwen4_linear_mixed;
mod qwen4_ngram;
mod qwen4_rows;
mod routed_device;
mod routed_moe_rows;
mod summation;
mod tail_kernels;
use super::*;
use crate::hip::ffi;
use atlas_backend::{
    NumericalExecutionOperation as Stage, NumericalPrimitive as Primitive, RotaryParameters,
};
pub(in crate::hip::memory) use qwen4_attention::SplitAttentionScratch;
use summation::parallel_flag;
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
    /// The backend's device scratch, grown to at least `byte_len` bytes. `hipFree` synchronises,
    /// so replacing a smaller scratch cannot pull it from under a queued launch.
    pub(super) fn scratch(&mut self, byte_len: u64) -> Result<(*mut c_void, u64), BackendError> {
        let fits =
            matches!(&self.scratch, Some(a) if a.byte_len >= byte_len && a.resource.is_some());
        if !fits {
            if let Some(mut old) = self.scratch.take()
                && old.resource.is_some()
            {
                match self.release_device_allocation(&mut old) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
            }
            match self.allocate_device_bytes(byte_len) {
                Ok(a) => self.scratch = Some(a),
                Err(e) => return Err(e),
            }
        }
        match &self.scratch {
            Some(RocmAllocation {
                byte_len,
                resource: Some(r),
                ..
            }) => Ok((r.pointer, *byte_len)),
            _ => Err(BackendError::AllocationAlreadyReleased {
                device: self.device.id(),
            }),
        }
    }
}
impl RmsNormalizationExecutionBackend for RocmDeviceMemory {
    fn execute_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        dtype: StoredDType,
        epsilon: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match normalization::validate(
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
}
impl RotaryExecutionBackend for RocmDeviceMemory {
    fn execute_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        p: RotaryParameters,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match rotary::validate(self.device.id(), &input, p, &output) {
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
}
impl SingleTokenAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_single_token_attention(
        &mut self,
        q: DeviceAllocationView<'_, Self::Allocation>,
        k: DeviceAllocationView<'_, Self::Allocation>,
        v: DeviceAllocationView<'_, Self::Allocation>,
        heads: u64,
        width: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match attention::validate(self.device.id(), &q, &k, &v, heads, width, &output) {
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
}
impl ResidualExecutionBackend for RocmDeviceMemory {
    fn execute_residual_add(
        &mut self,
        left: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match elementwise::validate(self.device.id(), &left, &right, features, &output) {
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
}
