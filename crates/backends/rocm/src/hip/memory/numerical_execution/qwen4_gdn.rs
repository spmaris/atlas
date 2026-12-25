use super::*;
use atlas_backend::implementer::qwen4::validate_gated_delta_net;
use atlas_core::RecurrenceArithmetic;

/// As the kernels' `kGdnChunkMin` and `kGdnChunkRows`.
const GDN_CHUNK_MIN: u32 = 4;
const GDN_CHUNK_ROWS: u32 = 512;

impl GatedDeltaNetExecutionBackend for RocmDeviceMemory {
    fn execute_gated_delta_net(
        &mut self,
        inputs: GatedDeltaNetInputs<'_, Self::Allocation>,
        weights: GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        mut state: GatedDeltaNetState<'_, Self::Allocation>,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_gated_delta_net(self.device.id(), &inputs, &weights, &g, &state, &output) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let activations = match (
            source(&inputs.qkv),
            source(&inputs.z),
            source(&inputs.beta),
            source(&inputs.alpha),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let parameters = match (
            source(&weights.conv),
            source(&weights.a_log),
            source(&weights.dt_bias),
            source(&weights.norm),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let (conv_offset, recurrent_offset, output_offset) = (
            state.conv.offset(),
            state.recurrent.offset(),
            output.offset(),
        );
        let targets = match (
            destination(&mut state.conv),
            destination(&mut state.recurrent),
            destination(&mut output),
        ) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let query_scale = (g.key_dim() as f64).powf(-0.5) as f32;
        // SAFETY: validated geometry proves every activation, parameter, state and
        // output span on the bound device; the conv tail, recurrent state and output
        // are unique exclusive borrows updated in place. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_gated_delta_net_v1(
                activations.0,
                inputs.qkv.offset(),
                activations.1,
                inputs.z.offset(),
                activations.2,
                inputs.beta.offset(),
                activations.3,
                inputs.alpha.offset(),
                parameters.0,
                weights.conv.offset(),
                parameters.1,
                weights.a_log.offset(),
                parameters.2,
                weights.dt_bias.offset(),
                parameters.3,
                weights.norm.offset(),
                g.key_heads(),
                g.value_heads(),
                g.key_dim(),
                g.value_dim(),
                g.conv_kernel(),
                g.l2_epsilon(),
                g.norm_epsilon(),
                query_scale,
                if g.weight_dtype() == StoredDType::F32 {
                    1
                } else {
                    2
                },
                u32::from(numerical::rounds_to_bf16(g.precision())),
                targets.0,
                conv_offset,
                targets.1,
                recurrent_offset,
                targets.2,
                output_offset,
                u32::from(self.fused_recurrence()),
            )
        };
        status(Primitive::GatedDeltaNet, Stage::Execute, value)
    }

    fn execute_gated_delta_net_rows(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        state: &mut GatedDeltaNetState<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        self.gated_delta_net_rows(inputs, weights, g, state, outputs, &mut [])
    }

    fn execute_gated_delta_net_rows_snapshots(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        state: &mut GatedDeltaNetState<'_, Self::Allocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        snapshots: &mut [Option<GatedDeltaNetState<'_, Self::Allocation>>],
    ) -> Result<(), BackendError> {
        if snapshots.len() != inputs.len() {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::GatedDeltaNet,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        self.gated_delta_net_rows(inputs, weights, g, state, outputs, snapshots)
    }

    fn execute_gated_delta_net_streams(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, Self::Allocation>],
        weights: &GatedDeltaNetWeights<'_, Self::Allocation>,
        g: GatedDeltaNetGeometry,
        states: &mut [GatedDeltaNetState<'_, Self::Allocation>],
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let used = match u32::try_from(inputs.len()) {
            Ok(used)
                if used > 0 && inputs.len() == outputs.len() && inputs.len() == states.len() =>
            {
                used
            }
            _ => {
                return Err(BackendError::NumericalGeometry {
                    primitive: NumericalPrimitive::GatedDeltaNet,
                    reason: NumericalGeometryFailure::SegmentCount,
                });
            }
        };
        let mut reads: [Vec<*const c_void>; 4] = Default::default();
        let mut read_offsets: [Vec<u64>; 4] = Default::default();
        let mut outs = Vec::with_capacity(inputs.len());
        let mut out_offsets = Vec::with_capacity(inputs.len());
        let mut convs = Vec::with_capacity(inputs.len());
        let mut recurrents = Vec::with_capacity(inputs.len());
        let mut state_offsets: [Vec<u64>; 2] = Default::default();
        for ((input, state), output) in inputs.iter().zip(states.iter_mut()).zip(outputs.iter_mut())
        {
            validate_gated_delta_net(self.device.id(), input, weights, &g, state, output)?;
            for (slot, view) in [&input.qkv, &input.z, &input.beta, &input.alpha]
                .into_iter()
                .enumerate()
            {
                reads[slot].push(source(view)?);
                read_offsets[slot].push(view.offset());
            }
            out_offsets.push(output.offset());
            outs.push(destination(output)?);
            state_offsets[0].push(state.conv.offset());
            state_offsets[1].push(state.recurrent.offset());
            convs.push(destination(&mut state.conv)?);
            recurrents.push(destination(&mut state.recurrent)?);
        }
        let parameters = (
            source(&weights.conv)?,
            source(&weights.a_log)?,
            source(&weights.dt_bias)?,
            source(&weights.norm)?,
        );
        bind_device(self.ordinal)?;
        let query_scale = (g.key_dim() as f64).powf(-0.5) as f32;
        // SAFETY: every stream is validated as the one-token call validates it, so each
        // activation, parameter, state and output span is on the bound device; outputs and
        // states are unique exclusive borrows and the pointer vectors outlive the call.
        let value = unsafe {
            ffi::atlas_hip_gated_delta_net_streams_v1(
                reads[0].as_ptr(),
                read_offsets[0].as_ptr(),
                reads[1].as_ptr(),
                read_offsets[1].as_ptr(),
                reads[2].as_ptr(),
                read_offsets[2].as_ptr(),
                reads[3].as_ptr(),
                read_offsets[3].as_ptr(),
                parameters.0,
                weights.conv.offset(),
                parameters.1,
                weights.a_log.offset(),
                parameters.2,
                weights.dt_bias.offset(),
                parameters.3,
                weights.norm.offset(),
                g.key_heads(),
                g.value_heads(),
                g.key_dim(),
                g.value_dim(),
                g.conv_kernel(),
                g.l2_epsilon(),
                g.norm_epsilon(),
                query_scale,
                if g.weight_dtype() == StoredDType::F32 {
                    1
                } else {
                    2
                },
                u32::from(numerical::rounds_to_bf16(g.precision())),
                convs.as_ptr(),
                state_offsets[0].as_ptr(),
                recurrents.as_ptr(),
                state_offsets[1].as_ptr(),
                outs.as_ptr(),
                out_offsets.as_ptr(),
                used,
                u32::from(self.fused_recurrence()),
            )
        };
        status(Primitive::GatedDeltaNet, Stage::Execute, value)
    }
}

impl RecurrenceArithmeticBackend for RocmDeviceMemory {
    fn set_recurrence_arithmetic(&mut self, arithmetic: RecurrenceArithmetic) {
        self.recurrence_arithmetic = arithmetic;
    }

    fn recurrence_arithmetic(&self) -> RecurrenceArithmetic {
        self.recurrence_arithmetic
    }
}

impl RocmDeviceMemory {
    fn fused_recurrence(&self) -> bool {
        self.recurrence_arithmetic == RecurrenceArithmetic::Fused
    }

    /// One rows launch; `snapshots` is empty (no snapshots) or has one entry per row.
    fn gated_delta_net_rows(
        &mut self,
        inputs: &[GatedDeltaNetInputs<'_, RocmAllocation>],
        weights: &GatedDeltaNetWeights<'_, RocmAllocation>,
        g: GatedDeltaNetGeometry,
        state: &mut GatedDeltaNetState<'_, RocmAllocation>,
        outputs: &mut [DeviceAllocationViewMut<'_, RocmAllocation>],
        snapshots: &mut [Option<GatedDeltaNetState<'_, RocmAllocation>>],
    ) -> Result<(), BackendError> {
        let used = match u32::try_from(inputs.len()) {
            Ok(used) if used > 0 && inputs.len() == outputs.len() => used,
            _ => {
                return Err(BackendError::NumericalGeometry {
                    primitive: NumericalPrimitive::GatedDeltaNet,
                    reason: NumericalGeometryFailure::SegmentCount,
                });
            }
        };
        let mut reads: [Vec<*const c_void>; 4] = Default::default();
        let mut read_offsets: [Vec<u64>; 4] = Default::default();
        let mut outs = Vec::with_capacity(inputs.len());
        let mut out_offsets = Vec::with_capacity(inputs.len());
        for (input, output) in inputs.iter().zip(outputs.iter_mut()) {
            validate_gated_delta_net(self.device.id(), input, weights, &g, state, output)?;
            for (slot, view) in [&input.qkv, &input.z, &input.beta, &input.alpha]
                .into_iter()
                .enumerate()
            {
                reads[slot].push(source(view)?);
                read_offsets[slot].push(view.offset());
            }
            out_offsets.push(output.offset());
            outs.push(destination(output)?);
        }
        // Null arrays when there are no snapshots; else one entry per row, null where `None`.
        let mut snaps: [Vec<*mut c_void>; 2] = Default::default();
        let mut snap_offsets: [Vec<u64>; 2] = Default::default();
        let rows = inputs.iter().zip(outputs.iter()).zip(snapshots.iter_mut());
        for ((input, output), snapshot) in rows {
            let Some(snapshot) = snapshot else {
                snaps.iter_mut().for_each(|v| v.push(std::ptr::null_mut()));
                snap_offsets.iter_mut().for_each(|v| v.push(0));
                continue;
            };
            validate_gated_delta_net(self.device.id(), input, weights, &g, snapshot, output)?;
            snap_offsets[0].push(snapshot.conv.offset());
            snap_offsets[1].push(snapshot.recurrent.offset());
            snaps[0].push(destination(&mut snapshot.conv)?);
            snaps[1].push(destination(&mut snapshot.recurrent)?);
        }
        let pointers = |v: &Vec<*mut c_void>| {
            if snapshots.is_empty() {
                std::ptr::null()
            } else {
                v.as_ptr()
            }
        };
        let offsets = |v: &Vec<u64>| {
            if snapshots.is_empty() {
                std::ptr::null()
            } else {
                v.as_ptr()
            }
        };
        let parameters = (
            source(&weights.conv)?,
            source(&weights.a_log)?,
            source(&weights.dt_bias)?,
            source(&weights.norm)?,
        );
        let (conv_offset, recurrent_offset) = (state.conv.offset(), state.recurrent.offset());
        let targets = (
            destination(&mut state.conv)?,
            destination(&mut state.recurrent)?,
        );
        bind_device(self.ordinal)?;
        let query_scale = (g.key_dim() as f64).powf(-0.5) as f32;
        // Consecutive tokens without snapshots take stages that need their own scratch.
        let chunk = if snapshots.is_empty() && used >= GDN_CHUNK_MIN {
            let per_row = 2 * (g.key_width() + g.value_width() + g.value_heads()) * 4;
            Some(self.scratch(per_row * u64::from(used.min(GDN_CHUNK_ROWS)))?)
        } else {
            None
        };
        let fused = self.fused_recurrence();
        // SAFETY: every row is validated as the one-token call validates it, so each
        // activation, parameter, state, snapshot and output span is on the bound
        // device; the outputs, the state and the snapshots are unique exclusive
        // borrows and the pointer and offset vectors outlive the call. The scratch
        // is the backend's own allocation.
        let value = unsafe {
            if let Some((scratch, scratch_bytes)) = chunk {
                ffi::atlas_hip_gated_delta_net_chunk_v1(
                    reads[0].as_ptr(),
                    read_offsets[0].as_ptr(),
                    reads[1].as_ptr(),
                    read_offsets[1].as_ptr(),
                    reads[2].as_ptr(),
                    read_offsets[2].as_ptr(),
                    reads[3].as_ptr(),
                    read_offsets[3].as_ptr(),
                    parameters.0,
                    weights.conv.offset(),
                    parameters.1,
                    weights.a_log.offset(),
                    parameters.2,
                    weights.dt_bias.offset(),
                    parameters.3,
                    weights.norm.offset(),
                    g.key_heads(),
                    g.value_heads(),
                    g.key_dim(),
                    g.value_dim(),
                    g.conv_kernel(),
                    g.l2_epsilon(),
                    g.norm_epsilon(),
                    query_scale,
                    if g.weight_dtype() == StoredDType::F32 {
                        1
                    } else {
                        2
                    },
                    u32::from(numerical::rounds_to_bf16(g.precision())),
                    targets.0,
                    conv_offset,
                    targets.1,
                    recurrent_offset,
                    outs.as_ptr(),
                    out_offsets.as_ptr(),
                    used,
                    scratch,
                    scratch_bytes,
                    u32::from(fused),
                )
            } else {
                ffi::atlas_hip_gated_delta_net_rows_snap_v1(
                    reads[0].as_ptr(),
                    read_offsets[0].as_ptr(),
                    reads[1].as_ptr(),
                    read_offsets[1].as_ptr(),
                    reads[2].as_ptr(),
                    read_offsets[2].as_ptr(),
                    reads[3].as_ptr(),
                    read_offsets[3].as_ptr(),
                    parameters.0,
                    weights.conv.offset(),
                    parameters.1,
                    weights.a_log.offset(),
                    parameters.2,
                    weights.dt_bias.offset(),
                    parameters.3,
                    weights.norm.offset(),
                    g.key_heads(),
                    g.value_heads(),
                    g.key_dim(),
                    g.value_dim(),
                    g.conv_kernel(),
                    g.l2_epsilon(),
                    g.norm_epsilon(),
                    query_scale,
                    if g.weight_dtype() == StoredDType::F32 {
                        1
                    } else {
                        2
                    },
                    u32::from(numerical::rounds_to_bf16(g.precision())),
                    targets.0,
                    conv_offset,
                    targets.1,
                    recurrent_offset,
                    outs.as_ptr(),
                    out_offsets.as_ptr(),
                    pointers(&snaps[0]),
                    offsets(&snap_offsets[0]),
                    pointers(&snaps[1]),
                    offsets(&snap_offsets[1]),
                    used,
                    u32::from(fused),
                )
            }
        };
        status(Primitive::GatedDeltaNet, Stage::Execute, value)
    }
}

unsafe extern "C" {
    fn atlas_hip_gdn_fused_engaged_v1() -> u64;
    fn atlas_hip_gdn_fused_steps_engaged_v1() -> u64;
}

impl RocmDeviceMemory {
    /// Launches so far in the process of the chunk recurrence in fused operations.
    #[must_use]
    pub fn fused_recurrences_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { atlas_hip_gdn_fused_engaged_v1() }
    }

    /// As `fused_recurrences_engaged`, of the launches that take a token of each
    /// stream or a few tokens of one.
    #[must_use]
    pub fn fused_recurrence_steps_engaged(&self) -> u64 {
        // SAFETY: a process-wide counter read without arguments.
        unsafe { atlas_hip_gdn_fused_steps_engaged_v1() }
    }
}
