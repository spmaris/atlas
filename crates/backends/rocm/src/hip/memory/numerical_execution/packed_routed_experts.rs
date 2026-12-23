use super::*;
use atlas_backend::{PackedExpertTable, PackedExpertViews, PackedMatrixViews};

fn raw_matrix(
    matrix: &PackedMatrixViews<'_, RocmAllocation>,
) -> Result<ffi::PackedMatrixV1, BackendError> {
    match (
        source(&matrix.codes),
        source(&matrix.block_scales),
        source(&matrix.tensor_scale),
    ) {
        (Ok(codes), Ok(scales), Ok(tensor_scale)) => Ok(ffi::PackedMatrixV1 {
            codes,
            codes_offset: matrix.codes.offset(),
            scales,
            scales_offset: matrix.block_scales.offset(),
            tensor_scale,
            tensor_scale_offset: matrix.tensor_scale.offset(),
        }),
        (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => Err(e),
    }
}

impl PackedRoutedExpertsBackend for RocmDeviceMemory {
    fn execute_packed_routed_experts(
        &mut self,
        input: DeviceAllocationView<'_, Self::Allocation>,
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        router_weights: &[f32],
        hidden: u64,
        intermediate: u64,
        precision: atlas_core::ActivationPrecision,
        mut activation: DeviceAllocationViewMut<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match atlas_backend::implementer::qwen4::validate_packed_routed_experts(
            self.device.id(),
            &input,
            experts,
            router_weights,
            hidden,
            intermediate,
            &activation,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let mut raw = Vec::with_capacity(experts.len());
        for expert in experts {
            match (raw_matrix(&expert.gate_up), raw_matrix(&expert.down)) {
                (Ok(gate_up), Ok(down)) => raw.push(ffi::PackedExpertV1 { gate_up, down }),
                (Err(e), _) | (_, Err(e)) => return Err(e),
            }
        }
        let x = match source(&input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (activation_offset, output_offset) = (activation.offset(), output.offset());
        let (a, y) = match (destination(&mut activation), destination(&mut output)) {
            (Ok(a), Ok(y)) => (a, y),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 input, every expert's code, scale and
        // tensor-scale span, the activation scratch and the F32 output on the bound device; the
        // expert table and weights outlive the call (the launch copies them into its arguments);
        // activation and output are distinct exclusive borrows and every owner survives launch and sync.
        let value = unsafe {
            ffi::atlas_hip_packed_routed_experts_v1(
                x,
                input.offset(),
                raw.as_ptr(),
                router_weights.as_ptr(),
                raw.len() as u32,
                hidden,
                intermediate,
                u32::from(atlas_backend::implementer::numerical::rounds_to_bf16(
                    precision,
                )),
                a,
                activation_offset,
                y,
                output_offset,
            )
        };
        status(Primitive::PackedRoutedExperts, Stage::Execute, value)
    }

    fn execute_packed_routed_experts_rows(
        &mut self,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        counts: &[usize],
        router_weights: &[f32],
        hidden: u64,
        intermediate: u64,
        precision: atlas_core::ActivationPrecision,
        activations: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        use atlas_backend::implementer::qwen4::{rows_consistent, validate_packed_routed_experts};
        if !rows_consistent(inputs.len(), experts.len(), counts, router_weights.len())
            || activations.len() != inputs.len()
            || outputs.len() != inputs.len()
            || u32::try_from(inputs.len()).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::PackedRoutedExperts,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        let rows = inputs.len();
        let (mut xs, mut x_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let (mut acts, mut act_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let (mut ys, mut y_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let mut row_counts = Vec::with_capacity(rows);
        let mut first = 0;
        for (((input, count), activation), output) in inputs
            .iter()
            .zip(counts)
            .zip(activations.iter_mut())
            .zip(outputs.iter_mut())
        {
            let last = first + count;
            validate_packed_routed_experts(
                self.device.id(),
                input,
                &experts[first..last],
                &router_weights[first..last],
                hidden,
                intermediate,
                activation,
                output,
            )?;
            first = last;
            row_counts.push(*count as u32);
            xs.push(source(input)?);
            x_offsets.push(input.offset());
            act_offsets.push(activation.offset());
            acts.push(destination(activation)?);
            y_offsets.push(output.offset());
            ys.push(destination(output)?);
        }
        let mut raw = Vec::with_capacity(experts.len());
        for expert in experts {
            raw.push(ffi::PackedExpertV1 {
                gate_up: raw_matrix(&expert.gate_up)?,
                down: raw_matrix(&expert.down)?,
            });
        }
        bind_device(self.ordinal)?;
        // SAFETY: every token is validated as `execute_packed_routed_experts` validates one, so
        // each input, expert span, activation scratch and output is on the bound device; the
        // activations and outputs are distinct exclusive borrows; the pointer, offset, count,
        // expert and weight vectors outlive the call (the launches copy them into their arguments).
        let value = unsafe {
            ffi::atlas_hip_packed_routed_experts_rows_v1(
                xs.as_ptr(),
                x_offsets.as_ptr(),
                raw.as_ptr(),
                router_weights.as_ptr(),
                row_counts.as_ptr(),
                rows as u32,
                hidden,
                intermediate,
                u32::from(atlas_backend::implementer::numerical::rounds_to_bf16(
                    precision,
                )),
                acts.as_ptr(),
                act_offsets.as_ptr(),
                ys.as_ptr(),
                y_offsets.as_ptr(),
            )
        };
        status(Primitive::PackedRoutedExperts, Stage::Execute, value)
    }

    fn packed_expert_table(
        &mut self,
        experts: &[PackedExpertViews<'_, Self::Allocation>],
        hidden: u64,
        intermediate: u64,
        top_k: usize,
    ) -> Result<Option<PackedExpertTable<Self::Allocation>>, BackendError> {
        let (Ok(count), Ok(k)) = (u32::try_from(experts.len()), u32::try_from(top_k)) else {
            return Ok(None);
        };
        let (Some(gate_up), Some(down)) = (
            intermediate
                .checked_mul(hidden)
                .and_then(|v| v.checked_mul(2)),
            hidden.checked_mul(intermediate),
        ) else {
            return Ok(None);
        };
        let mut raw = Vec::with_capacity(experts.len());
        for expert in experts {
            for (matrix, elements) in [(&expert.gate_up, gate_up), (&expert.down, down)] {
                atlas_backend::implementer::numerical::check_reads(
                    self.device.id(),
                    &[
                        (&matrix.codes, elements / 2, 1, NumericalOperand::Weights),
                        (
                            &matrix.block_scales,
                            elements / E2M1_BLOCK,
                            1,
                            NumericalOperand::Scales,
                        ),
                        (&matrix.tensor_scale, 4, 4, NumericalOperand::Scale),
                    ],
                )?;
            }
            raw.push(ffi::PackedExpertV1 {
                gate_up: raw_matrix(&expert.gate_up)?,
                down: raw_matrix(&expert.down)?,
            });
        }
        let bytes = u64::from(count) * TABLE_ENTRY_BYTES;
        if count == 0 || k == 0 {
            return Ok(None);
        }
        let mut allocation = self.allocate_device_bytes(bytes)?;
        let built = (|| {
            let mut view = DeviceAllocationViewMut::new(&mut allocation, 0, bytes)?;
            let table = destination(&mut view)?;
            bind_device(self.ordinal)?;
            let mut flags = 0_u32;
            // SAFETY: `raw` holds `count` expert records whose views are on this device; the
            // native builder validates every span, writes at most `bytes` bytes of the fresh
            // allocation `table` (a synchronous copy) and writes `flags`, which outlives the call.
            let value = unsafe {
                ffi::atlas_hip_qwen4_expert_table_v1(
                    raw.as_ptr(),
                    count,
                    hidden,
                    intermediate,
                    k,
                    table,
                    0,
                    bytes,
                    &raw mut flags,
                )
            };
            status(Primitive::PackedRoutedExperts, Stage::Execute, value).map(|()| flags)
        })();
        match built {
            Ok(flags) if flags != 0 => Ok(Some(PackedExpertTable {
                allocation,
                candidates: experts.len(),
                flags,
            })),
            Ok(_) => self
                .release_device_allocation(&mut allocation)
                .map(|()| None),
            Err(error) => {
                // The build failure is the error reported.
                let _ = self.release_device_allocation(&mut allocation);
                Err(error)
            }
        }
    }

    fn execute_routed_experts_rows(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        table: &PackedExpertTable<Self::Allocation>,
        top_k: usize,
        inputs: &[DeviceAllocationView<'_, Self::Allocation>],
        hidden: u64,
        intermediate: u64,
        precision: atlas_core::ActivationPrecision,
        mut selection: DeviceAllocationViewMut<'_, Self::Allocation>,
        activations: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        scratch: Option<DeviceAllocationViewMut<'_, Self::Allocation>>,
    ) -> Result<(), BackendError> {
        use atlas_backend::implementer::numerical::{check_mut, check_read};
        let geometry = |reason| BackendError::NumericalGeometry {
            primitive: Primitive::PackedRoutedExperts,
            reason,
        };
        let rows = inputs.len();
        let (Ok(rows32), Ok(k), Ok(candidates)) = (
            u32::try_from(rows),
            u32::try_from(top_k),
            u32::try_from(table.candidates),
        ) else {
            return Err(geometry(NumericalGeometryFailure::SegmentCount));
        };
        if rows == 0
            || activations.len() != rows
            || outputs.len() != rows
            || top_k == 0
            || top_k > atlas_backend::MAX_PACKED_ROUTED_EXPERTS
            || table.candidates < top_k
        {
            return Err(geometry(NumericalGeometryFailure::SegmentCount));
        }
        if hidden == 0
            || intermediate == 0
            || !hidden.is_multiple_of(E2M1_BLOCK)
            || !intermediate.is_multiple_of(E2M1_BLOCK)
        {
            return Err(geometry(NumericalGeometryFailure::Block));
        }
        let overflow = || geometry(NumericalGeometryFailure::Overflow);
        let logit_bytes = u64::from(rows32)
            .checked_mul(u64::from(candidates) * 4)
            .ok_or_else(overflow)?;
        let selection_bytes = u64::from(rows32) * u64::from(k) * 8;
        let hidden_bytes = hidden.checked_mul(4).ok_or_else(overflow)?;
        let activation_bytes = intermediate
            .checked_mul(u64::from(k) * 4)
            .ok_or_else(overflow)?;
        let device = self.device.id();
        let table_view = DeviceAllocationView::new(
            &table.allocation,
            0,
            u64::from(candidates) * TABLE_ENTRY_BYTES,
        )?;
        check_read(device, &logits, logit_bytes, 4, NumericalOperand::Scores)?;
        check_read(
            device,
            &table_view,
            table_view.length(),
            8,
            NumericalOperand::Weights,
        )?;
        check_mut(device, &selection, selection_bytes, NumericalOperand::State)?;
        let (mut xs, mut x_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let (mut acts, mut act_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        let (mut ys, mut y_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for ((input, activation), output) in inputs
            .iter()
            .zip(activations.iter_mut())
            .zip(outputs.iter_mut())
        {
            check_read(device, input, hidden_bytes, 4, NumericalOperand::Input)?;
            check_mut(
                device,
                activation,
                activation_bytes,
                NumericalOperand::State,
            )?;
            check_mut(device, output, hidden_bytes, NumericalOperand::Output)?;
            xs.push(source(input)?);
            x_offsets.push(input.offset());
            act_offsets.push(activation.offset());
            acts.push(destination(activation)?);
            y_offsets.push(output.offset());
            ys.push(destination(output)?);
        }
        let (large, large_offset) = match scratch {
            Some(mut scratch) => {
                if rows > atlas_backend::MAX_LARGE_ROUTED_ROWS {
                    return Err(geometry(NumericalGeometryFailure::SegmentCount));
                }
                let bytes = atlas_backend::large_routed_scratch_bytes(top_k, hidden)
                    .ok_or_else(overflow)?;
                check_mut(device, &scratch, bytes, NumericalOperand::State)?;
                let offset = scratch.offset();
                (destination(&mut scratch)?, offset)
            }
            None => (std::ptr::null_mut(), 0),
        };
        let (fast, fast_bytes) = match large.is_null() {
            false if self.linear_arithmetic == atlas_core::LinearArithmetic::Fast => self
                .fast_experts_scratch(top_k, hidden.max(intermediate), candidates)
                .unwrap_or((std::ptr::null_mut(), 0)),
            _ => (std::ptr::null_mut(), 0),
        };
        let (scores, experts) = (source(&logits)?, source(&table_view)?);
        let selection_offset = selection.offset();
        let picked = destination(&mut selection)?;
        bind_device(self.ordinal)?;
        // SAFETY: the logits, expert table, selection and large scratch, every input, activation
        // scratch and output are validated on the bound device at their exact lengths; the
        // scratches, activations and outputs are distinct exclusive borrows; the pointer and offset vectors outlive the
        // call (the launches copy them into their arguments) and every owner survives the launches. The fast
        // scratch is the backend's own allocation of the passed size, or null.
        let value = unsafe {
            ffi::atlas_hip_qwen4_routed_experts_rows_v1(
                scores,
                logits.offset(),
                candidates,
                k,
                experts,
                0,
                table.flags,
                picked,
                selection_offset,
                xs.as_ptr(),
                x_offsets.as_ptr(),
                rows32,
                hidden,
                intermediate,
                u32::from(atlas_backend::implementer::numerical::rounds_to_bf16(
                    precision,
                )),
                acts.as_ptr(),
                act_offsets.as_ptr(),
                ys.as_ptr(),
                y_offsets.as_ptr(),
                large,
                large_offset,
                fast,
                fast_bytes,
            )
        };
        status(Primitive::PackedRoutedExperts, Stage::Execute, value)
    }

    fn execute_routed_experts_device(
        &mut self,
        logits: DeviceAllocationView<'_, Self::Allocation>,
        table: &PackedExpertTable<Self::Allocation>,
        top_k: usize,
        input: DeviceAllocationView<'_, Self::Allocation>,
        hidden: u64,
        intermediate: u64,
        precision: atlas_core::ActivationPrecision,
        selected: bool,
        selection: DeviceAllocationViewMut<'_, Self::Allocation>,
        activation: DeviceAllocationViewMut<'_, Self::Allocation>,
        output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        super::routed_device::run(
            self,
            (logits, table, top_k, input),
            (hidden, intermediate, precision, selected),
            (selection, activation, output),
        )
    }

    fn execute_routed_moe_rows(
        &mut self,
        operands: atlas_backend::RoutedMoeRows<'_, Self::Allocation>,
        targets: atlas_backend::RoutedMoeRowsMut<'_, Self::Allocation>,
    ) -> Result<bool, BackendError> {
        super::routed_moe_rows::run(self, &operands, targets)
    }
}

/// Bytes of one expert in a device expert table: six device pointers.
pub(super) const TABLE_ENTRY_BYTES: u64 = 48;
