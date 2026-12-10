use super::*;

impl LinearExecutionBackend for ReferenceDeviceMemory {
    fn execute_linear_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match LinearGeometry::new(input_features, output_features, dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match geometry.validate_views(self.device.id(), &input, &weights, dtype, &output) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let n = match device_length_to_usize(input_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let m = match device_length_to_usize(output_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let ix = match device_length_to_usize(input.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let wx = match device_length_to_usize(weights.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let ox = match device_length_to_usize(output.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_data = match input.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: input.device_id(),
                });
            }
        };
        let weight_data = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        self.execute_linear_calls = match self.execute_linear_calls.checked_add(1) {
            Some(value) => value,
            None => return Err(BackendError::LinearCallCounterOverflow),
        };
        let operation = LinearExecutionOperation::Execute;
        let serial = output.allocation_mut().serial;
        if self.faults.execute_linear == Some(self.execute_linear_calls) {
            match self.linear_event(Some(serial), geometry.output_bytes(), true) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            return Err(BackendError::ReferenceLinearFault {
                operation,
                call: self.execute_linear_calls,
            });
        }
        let out_device = output.device_id();
        let out = match output.allocation_mut().resource.as_mut() {
            Some(value) => value,
            None => return Err(BackendError::AllocationAlreadyReleased { device: out_device }),
        };
        let stride = if dtype == StoredDType::Bf16 { 2 } else { 4 };
        for row in 0..m {
            // Blocked accumulation: every 128-column block is summed
            // sequentially from zero and the block partials are then summed in
            // order, exactly as the independent oracle (and the HIP kernel) do.
            let mut sum = 0_f32;
            let mut partial = 0_f32;
            for column in 0..n {
                if column != 0 && column % LINEAR_ACCUMULATION_BLOCK == 0 {
                    sum += partial;
                    partial = 0_f32;
                }
                let i = ix + column * 4;
                let x = f32::from_le_bytes([
                    input_data[i],
                    input_data[i + 1],
                    input_data[i + 2],
                    input_data[i + 3],
                ]);
                let w = wx + (row * n + column) * stride;
                let weight = if stride == 2 {
                    f32::from_bits(
                        u32::from(u16::from_le_bytes([weight_data[w], weight_data[w + 1]])) << 16,
                    )
                } else {
                    f32::from_le_bytes([
                        weight_data[w],
                        weight_data[w + 1],
                        weight_data[w + 2],
                        weight_data[w + 3],
                    ])
                };
                partial += x * weight;
            }
            sum += partial;
            out[ox + row * 4..ox + row * 4 + 4].copy_from_slice(&sum.to_le_bytes());
        }
        self.linear_event(Some(serial), geometry.output_bytes(), false)
    }
}

impl EmbeddingExecutionBackend for ReferenceDeviceMemory {
    fn execute_embedding_to_f32(
        &mut self,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        shape: &[u64],
        stored_dtype: StoredDType,
        token: TokenId,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        let geometry = match validate_embedding_geometry(
            self.device.id(),
            &weights,
            shape,
            stored_dtype,
            token,
            &output,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let call = match Self::next_embedding_call(
            &mut self.execute_embedding_calls,
            EmbeddingExecutionOperation::Execute,
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(error) = self.fire_embedding_fault(
            self.faults.execute_embedding,
            call,
            EmbeddingExecutionOperation::Execute,
            ReferenceOperation::ExecuteEmbedding,
            Some(output.allocation_mut().serial),
            geometry.output_bytes,
        ) {
            return Err(error);
        }
        let input_start = match weights.offset().checked_add(geometry.row_offset) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let input_end = match input_start.checked_add(geometry.row_bytes) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let input_start = match device_length_to_usize(input_start) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_end = match device_length_to_usize(input_end) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let input_resource = match weights.allocation().resource.as_ref() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: weights.device_id(),
                });
            }
        };
        let row = &input_resource[input_start..input_end];
        let output_start = match device_length_to_usize(output.offset()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_end_u64 = match output.offset().checked_add(geometry.output_bytes) {
            Some(value) => value,
            None => return Err(BackendError::EmbeddingGeometryOverflow),
        };
        let output_end = match device_length_to_usize(output_end_u64) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let output_offset = output.offset();
        let output_allocation = output.allocation_mut();
        let output_serial = output_allocation.serial;
        let output_resource = match output_allocation.resource.as_mut() {
            Some(value) => value,
            None => {
                return Err(BackendError::AllocationAlreadyReleased {
                    device: output_allocation.device,
                });
            }
        };
        match stored_dtype {
            StoredDType::F32 => output_resource[output_start..output_end].copy_from_slice(row),
            StoredDType::Bf16 => {
                let (targets, _) = output_resource[output_start..output_end].as_chunks_mut::<4>();
                for (source, target) in row.as_chunks::<2>().0.iter().zip(targets.iter_mut()) {
                    let bits = u16::from_le_bytes([source[0], source[1]]);
                    target.copy_from_slice(&f32::from_bits(u32::from(bits) << 16).to_le_bytes());
                }
            }
            _ => return Err(BackendError::UnsupportedEmbeddingDType { stored_dtype }),
        }
        record_execution(
            &self.journal,
            ReferenceEvent {
                operation: ReferenceOperation::ExecuteEmbedding,
                allocation: Some(output_serial),
                offset: output_offset,
                byte_len: geometry.output_bytes,
                outcome: DeviceMemoryOutcome::Completed,
                release_kind: None,
            },
        )
    }
}
