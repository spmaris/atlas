use super::*;

impl UnweightedRmsNormalizationExecutionBackend for ReferenceDeviceMemory {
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
}

impl TailRotaryExecutionBackend for ReferenceDeviceMemory {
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
}

impl SinkAttentionExecutionBackend for ReferenceDeviceMemory {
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
                        .as_chunks::<2>()
                        .0
                        .iter()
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
}

impl ActivationQuantizationExecutionBackend for ReferenceDeviceMemory {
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
}

impl KvFakeQuantizationExecutionBackend for ReferenceDeviceMemory {
    fn execute_kv_fake_quantization(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: KvFakeQuantizationGeometry,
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
}

impl Bf16RoundingExecutionBackend for ReferenceDeviceMemory {
    fn execute_bf16_rounding(
        &mut self,
        mut span: DeviceAllocationViewMut<'_, Self::Allocation>,
        g: Bf16RoundingGeometry,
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
}
