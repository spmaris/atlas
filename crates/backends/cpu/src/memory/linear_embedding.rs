use super::{stored_row::decode_row, *};

impl ReferenceDeviceMemory {
    #[allow(
        clippy::too_many_arguments,
        reason = "the operands of one product, as in the backend trait"
    )]
    fn linear_to_f32(
        &mut self,
        input: &DeviceAllocationView<'_, ReferenceAllocation>,
        activation_scales: Option<(&DeviceAllocationView<'_, ReferenceAllocation>, u64)>,
        weights: &DeviceAllocationView<'_, ReferenceAllocation>,
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
        output: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError> {
        let geometry = match LinearGeometry::new(input_features, output_features, dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match geometry.validate_views(self.device.id(), input, weights, dtype, output) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let scale_data = match activation_scales {
            Some((scales, block)) => {
                match geometry.validate_activation_scales(self.device.id(), scales, block) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                let start = match device_length_to_usize(scales.offset()) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                match scales.allocation().require_device() {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                match scales.allocation().resource.as_ref() {
                    Some(value) => Some(&value[start..]),
                    None => {
                        return Err(BackendError::AllocationAlreadyReleased {
                            device: scales.device_id(),
                        });
                    }
                }
            }
            None => None,
        };
        let block_columns = match activation_scales {
            Some((_, block)) => match device_length_to_usize(block) {
                Ok(value) => value,
                Err(error) => return Err(error),
            },
            None => LINEAR_ACCUMULATION_BLOCK,
        };
        let row_bytes = match device_length_to_usize(geometry.weight_bytes() / output_features) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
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
        match input.allocation().require_device() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match weights.allocation().require_device() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match output.allocation_mut().require_device() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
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
        let mut x = Vec::with_capacity(n);
        match decode_row(&input_data[ix..ix + n * 4], StoredDType::F32, &mut x) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let mut row_values = Vec::with_capacity(n);
        for row in 0..m {
            row_values.clear();
            let start = wx + row * row_bytes;
            match decode_row(
                &weight_data[start..start + row_bytes],
                dtype,
                &mut row_values,
            ) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
            // Blocked accumulation: every block of columns is summed
            // sequentially from zero and the block partials are then summed in
            // order, exactly as the independent oracle (and the HIP kernel) do.
            let mut sum = 0_f32;
            for (block, (xs, ws)) in x
                .chunks(block_columns)
                .zip(row_values.chunks(block_columns))
                .enumerate()
            {
                let mut partial = 0_f32;
                for (x, weight) in xs.iter().zip(ws) {
                    partial += x * weight;
                }
                if let Some(scales) = scale_data {
                    let at = block * 4;
                    partial *= f32::from_le_bytes([
                        scales[at],
                        scales[at + 1],
                        scales[at + 2],
                        scales[at + 3],
                    ]);
                }
                sum += partial;
            }
            out[ox + row * 4..ox + row * 4 + 4].copy_from_slice(&sum.to_le_bytes());
        }
        self.linear_event(Some(serial), geometry.output_bytes(), false)
    }
}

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
        self.linear_to_f32(
            &input,
            None,
            &weights,
            input_features,
            output_features,
            dtype,
            &mut output,
        )
    }

    fn execute_linear_with_activation_scales_to_f32(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        activation_scales: DeviceAllocationView<'_, Self::Allocation>,
        weights: DeviceAllocationView<'_, Self::Allocation>,
        activation_block: u64,
        input_features: u64,
        output_features: u64,
        dtype: StoredDType,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.linear_to_f32(
            &input,
            Some((&activation_scales, activation_block)),
            &weights,
            input_features,
            output_features,
            dtype,
            &mut output,
        )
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
        match weights.allocation().require_device() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        match output.allocation_mut().require_device() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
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
            StoredDType::Bf16 | StoredDType::Q8Block32 => {
                let mut values = Vec::with_capacity((output_end - output_start) / 4);
                match decode_row(row, stored_dtype, &mut values) {
                    Ok(()) => {}
                    Err(error) => return Err(error),
                }
                let (targets, _) = output_resource[output_start..output_end].as_chunks_mut::<4>();
                for (value, target) in values.iter().zip(targets.iter_mut()) {
                    *target = value.to_le_bytes();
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
