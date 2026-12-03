use super::super::*;

impl OverlappedCompressorPoolExecutionBackend for ReferenceDeviceMemory {
    fn execute_overlapped_compressor_pool(
        &mut self,
        previous: Option<PreviousPoolGroup<'_, Self::Allocation>>,
        values: DeviceAllocationView<'_, Self::Allocation>,
        scores: DeviceAllocationView<'_, Self::Allocation>,
        position_bias: DeviceAllocationView<'_, Self::Allocation>,
        g: OverlappedCompressorPoolGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match g.validate(
            self.device.id(),
            &previous,
            &values,
            &scores,
            &position_bias,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let previous_planes = match &previous {
            Some(group) => {
                let pv = match source(&group.values) {
                    Ok(bytes) => f32_vec(bytes),
                    Err(e) => return Err(e),
                };
                let ps = match source(&group.scores) {
                    Ok(bytes) => f32_vec(bytes),
                    Err(e) => return Err(e),
                };
                Some((pv, ps))
            }
            None => None,
        };
        let v = match source(&values) {
            Ok(bytes) => f32_vec(bytes),
            Err(e) => return Err(e),
        };
        let s = match source(&scores) {
            Ok(bytes) => f32_vec(bytes),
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
                    f32_vec(bytes)
                }
            }
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        match self.numerical_begin(
            Primitive::OverlappedCompressorPool,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let y = crate::indexer::reference_overlapped_pool(
            g,
            previous_planes
                .as_ref()
                .map(|(pv, ps)| (pv.as_slice(), ps.as_slice())),
            &v,
            &s,
            &b,
        );
        match destination(&mut output) {
            Ok(bytes) => put_all(bytes, &y),
            Err(e) => return Err(e),
        }
        self.numerical_finish(
            Primitive::OverlappedCompressorPool,
            Stage::Execute,
            Some(serial),
            offset,
            g.output_bytes(),
        )
    }
    fn synchronize_overlapped_compressor_pool(&mut self) -> Result<(), BackendError> {
        self.numerical_sync(Primitive::OverlappedCompressorPool)
    }
}
