use super::*;
impl UnweightedRmsNormalizationExecutionBackend for RocmDeviceMemory {
    fn execute_unweighted_rms_normalization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: UnweightedRmsGeometry,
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
}

impl TailRotaryExecutionBackend for RocmDeviceMemory {
    fn execute_tail_rotary(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: TailRotaryGeometry,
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
}

impl SinkAttentionExecutionBackend for RocmDeviceMemory {
    fn execute_sink_attention(
        &mut self,
        query: DeviceAllocationView<'_, Self::Allocation>,
        keys: DeviceAllocationView<'_, Self::Allocation>,
        sinks: DeviceAllocationView<'_, Self::Allocation>,
        g: SinkAttentionGeometry,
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
}

impl ActivationQuantizationExecutionBackend for RocmDeviceMemory {
    fn execute_activation_quantization(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        g: ActivationQuantizationGeometry,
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
}

impl KvFakeQuantizationExecutionBackend for RocmDeviceMemory {
    fn execute_kv_fake_quantization(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: KvFakeQuantizationGeometry,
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
        let value = unsafe {
            match g.format() {
                FakeQuantizationFormat::Fp8 => {
                    ffi::atlas_hip_kv_fake_quant_v1(y, offset, g.elements(), g.block())
                }
                FakeQuantizationFormat::Fp4(scale) => ffi::atlas_hip_fp4_fake_quant_v1(
                    y,
                    offset,
                    g.elements(),
                    g.block(),
                    match scale {
                        Fp4Scale::PowerOfTwo => 0,
                        Fp4Scale::E4m3 => 1,
                    },
                ),
            }
        };
        status(Primitive::KvFakeQuantization, Stage::Execute, value)
    }
}

impl Bf16RoundingExecutionBackend for RocmDeviceMemory {
    fn execute_bf16_rounding(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: Bf16RoundingGeometry,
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
}
