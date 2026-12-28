use super::*;
impl PackedF4ExecutionBackend for RocmDeviceMemory {
    fn execute_packed_f4_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: PackedF4Geometry,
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
        g: PackedF4Geometry,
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
    fn execute_packed_f4_rows_to_f32(
        &mut self,
        input: PackedF4RowInput<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: PackedF4RowsGeometry,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.packed_f4_rows(&input, &weights, &scales, g, output)
    }
}

impl BlockScaledFp8LinearBackend for RocmDeviceMemory {
    fn execute_block_scaled_fp8_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        scales: DeviceAllocationView<'_, Self::Allocation>,
        g: BlockScaledFp8Geometry,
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
                u64::from(g.block_edge().get()),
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
        g: BlockScaledFp8Geometry,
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
                u64::from(g.block_edge().get()),
                g.in_features(),
                g.out_features(),
                y,
                offset,
            )
        };
        status(Primitive::BlockScaledFp8Linear, Stage::Execute, value)
    }
}

impl SiluExecutionBackend for RocmDeviceMemory {
    fn execute_silu(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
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
}

impl MultiplyExecutionBackend for RocmDeviceMemory {
    fn execute_multiply(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        right: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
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
        match numerical::check_read(self.device.id(), &right, bytes, 4, NumericalOperand::Right) {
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
}

impl ScaleExecutionBackend for RocmDeviceMemory {
    fn execute_scale(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        features: u64,
        scalar: f32,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let bytes = match expert::validate(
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
}
