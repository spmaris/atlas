use super::super::*;

impl CompressorPoolExecutionBackend for ReferenceDeviceMemory {
    fn execute_compressor_pool(
        &mut self,
        values: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        position_bias: DeviceAllocationView<'_, Self::Allocation>,
        g: CompressorPoolGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(self.device.id(), &values, &scores, &position_bias, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let v = match source(&values) {
            Ok(v) => v
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>(),
            Err(e) => return Err(e),
        };
        let s = match source(&scores) {
            Ok(v) => v
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>(),
            Err(e) => return Err(e),
        };
        let b: Vec<f32> = match source(&position_bias) {
            Ok(bytes) => {
                if g.bias_dtype() == StoredDType::Bf16 {
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                        .collect()
                } else {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                }
            }
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::CompressorPool,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::compressor_pool::reference_compressor_pool(g, &v, &s, &b);
        match destination(&mut output) {
            Ok(bytes) => {
                for (i, value) in y.iter().enumerate() {
                    put(bytes, i, *value);
                }
            }
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::CompressorPool,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
    fn synchronize_compressor_pool(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::CompressorPool)
    }
}
