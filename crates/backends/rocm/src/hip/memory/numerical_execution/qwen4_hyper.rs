use super::fast_hyper_mix::MixRowPointers;
use super::*;
use atlas_backend::implementer::qwen4::{validate_low_rank_combine, validate_low_rank_mix};

pub(super) fn dtype_code(dtype: StoredDType) -> u32 {
    if dtype == StoredDType::F32 { 1 } else { 2 }
}

impl RocmDeviceMemory {
    fn low_rank_mix(
        &mut self,
        streams: &DeviceAllocationView<'_, RocmAllocation>,
        weights: &LowRankHyperWeights<'_, RocmAllocation>,
        inject: Option<&mut HyperInject<'_, RocmAllocation>>,
        g: &LowRankHyperGeometry,
        mixed: &mut DeviceAllocationViewMut<'_, RocmAllocation>,
    ) -> Result<(), BackendError> {
        match super::qwen4_linear::refuse_mixed_int8(
            weights.down_scale.is_some(),
            weights.up_scale.is_some(),
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        match validate_low_rank_mix(
            self.device.id(),
            streams,
            weights,
            inject.as_deref(),
            g,
            mixed,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let pointers = match (
            source(streams),
            source(&weights.norm),
            source(&weights.down),
            source(&weights.up),
        ) {
            (Ok(a), Ok(b), Ok(c), Ok(d)) => (a, b, c, d),
            (Err(e), ..) | (_, Err(e), ..) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return Err(e);
            }
        };
        let (inject_weights, inject_weights_offset) = match inject.as_deref() {
            Some(site) => match source(&site.weights) {
                Ok(p) => (p, site.weights.offset()),
                Err(e) => return Err(e),
            },
            None => (std::ptr::null(), 0),
        };
        let (inject_output, inject_output_offset) = match inject {
            Some(site) => {
                let offset = site.output.offset();
                match destination(&mut site.output) {
                    Ok(p) => (p, offset),
                    Err(e) => return Err(e),
                }
            }
            None => (std::ptr::null_mut(), 0),
        };
        let scales = match (
            super::qwen4_linear::scales_source(weights.down_scale.as_ref()),
            super::qwen4_linear::scales_source(weights.up_scale.as_ref()),
        ) {
            (Ok(down), Ok(up)) => (down, up),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let width = g.streams().saturating_mul(g.hidden());
        if self.takes_fast_mix(weights) {
            bind_device(self.ordinal)?;
            let inject_pointer = [inject_output];
            let count = usize::from(!inject_output.is_null());
            if self.try_fast_hyper_mix_rows(
                &MixRowPointers {
                    sources: &[pointers.0],
                    source_offsets: &[streams.offset()],
                    inject_weights: (inject_weights, inject_weights_offset),
                    injects: &inject_pointer[..count],
                    inject_offsets: &[inject_output_offset][..count],
                    mixed: &[destination(mixed)?],
                    mixed_offsets: &[mixed.offset()],
                },
                weights,
                g,
            )? {
                return Ok(());
            }
        }
        let (scratch, scratch_bytes) =
            match self.scratch(width.saturating_add(g.rank()).saturating_mul(4)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let mixed_offset = mixed.offset();
        let out = match destination(mixed) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match bind_device(self.ordinal) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        // SAFETY: validated geometry proves the F32 bundle, the three (and the optional
        // inject) weight spans, the inject output and the mixed output on the bound device;
        // the outputs are unique exclusive borrows and every owner survives launch and sync.
        // The scratch is the backend's own allocation of at least `scratch_bytes`.
        // Null inject pointers are paired and mean "no inject".
        let value = unsafe {
            ffi::atlas_hip_low_rank_hyper_mix_v1(
                pointers.0,
                streams.offset(),
                pointers.1,
                weights.norm.offset(),
                pointers.2,
                weights.down.offset(),
                pointers.3,
                weights.up.offset(),
                scales.0.0,
                scales.0.1,
                scales.1.0,
                scales.1.1,
                inject_weights,
                inject_weights_offset,
                inject_output,
                inject_output_offset,
                g.streams(),
                g.hidden(),
                g.rank(),
                g.epsilon(),
                dtype_code(g.weight_dtype()),
                u32::from(numerical::rounds_to_bf16(g.precision())),
                scratch,
                scratch_bytes,
                out,
                mixed_offset,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)
    }

    /// `low_rank_mix` of every bundle in one native call; each row is
    /// validated as the one-bundle call validates it.
    fn low_rank_mix_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, RocmAllocation>],
        weights: &LowRankHyperWeights<'_, RocmAllocation>,
        inject_weights: Option<&DeviceAllocationView<'_, RocmAllocation>>,
        inject_outputs: &mut [DeviceAllocationViewMut<'_, RocmAllocation>],
        g: &LowRankHyperGeometry,
        mixed: &mut [DeviceAllocationViewMut<'_, RocmAllocation>],
    ) -> Result<(), BackendError> {
        super::qwen4_linear::refuse_mixed_int8(
            weights.down_scale.is_some(),
            weights.up_scale.is_some(),
        )?;
        let used = streams.len();
        if used == 0
            || mixed.len() != used
            || (inject_weights.is_some() && inject_outputs.len() != used)
            || u32::try_from(used).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::LowRankHyperConnection,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        let mut sources = Vec::with_capacity(used);
        let mut source_offsets = Vec::with_capacity(used);
        let mut outs = Vec::with_capacity(used);
        let mut out_offsets = Vec::with_capacity(used);
        let mut injects = Vec::with_capacity(used);
        let mut inject_offsets = Vec::with_capacity(used);
        for (row, (bundle, out)) in streams.iter().zip(mixed.iter_mut()).enumerate() {
            let mut site = match (inject_weights, inject_outputs.get_mut(row)) {
                (Some(w), Some(o)) => Some(HyperInject {
                    weights: w.reborrow(),
                    output: o.reborrow(),
                }),
                _ => None,
            };
            validate_low_rank_mix(self.device.id(), bundle, weights, site.as_ref(), g, out)?;
            sources.push(source(bundle)?);
            source_offsets.push(bundle.offset());
            out_offsets.push(out.offset());
            outs.push(destination(out)?);
            if let Some(site) = site.as_mut() {
                inject_offsets.push(site.output.offset());
                injects.push(destination(&mut site.output)?);
            }
        }
        let (inject_weights, inject_weights_offset) = match inject_weights {
            Some(w) => (source(w)?, w.offset()),
            None => (std::ptr::null(), 0),
        };
        let norm = source(&weights.norm)?;
        let down = source(&weights.down)?;
        let up = source(&weights.up)?;
        let down_scales = super::qwen4_linear::scales_source(weights.down_scale.as_ref())?;
        let up_scales = super::qwen4_linear::scales_source(weights.up_scale.as_ref())?;
        if self.takes_fast_mix(weights) {
            bind_device(self.ordinal)?;
            if self.try_fast_hyper_mix_rows(
                &MixRowPointers {
                    sources: &sources,
                    source_offsets: &source_offsets,
                    inject_weights: (inject_weights, inject_weights_offset),
                    injects: &injects,
                    inject_offsets: &inject_offsets,
                    mixed: &outs,
                    mixed_offsets: &out_offsets,
                },
                weights,
                g,
            )? {
                return Ok(());
            }
        }
        let width = g.streams().saturating_mul(g.hidden());
        let rows_at_once = used.min(64) as u64;
        let (scratch, scratch_bytes) = self.scratch(
            width
                .saturating_add(g.rank())
                .saturating_mul(4)
                .saturating_mul(rows_at_once),
        )?;
        bind_device(self.ordinal)?;
        // SAFETY: every row is validated as `low_rank_mix` validates one, so each bundle,
        // weight, inject output and mixed output span is on the bound device; the outputs
        // are unique exclusive borrows; the pointer and offset vectors outlive the call and
        // the scratch holds `rows_at_once` rows of the one-row scratch.
        let value = unsafe {
            ffi::atlas_hip_low_rank_hyper_mix_rows_v1(
                sources.as_ptr(),
                source_offsets.as_ptr(),
                norm,
                weights.norm.offset(),
                down,
                weights.down.offset(),
                up,
                weights.up.offset(),
                down_scales.0,
                down_scales.1,
                up_scales.0,
                up_scales.1,
                inject_weights,
                inject_weights_offset,
                if injects.is_empty() {
                    std::ptr::null()
                } else {
                    injects.as_ptr()
                },
                if injects.is_empty() {
                    std::ptr::null()
                } else {
                    inject_offsets.as_ptr()
                },
                outs.as_ptr(),
                out_offsets.as_ptr(),
                used as u32,
                g.streams(),
                g.hidden(),
                g.rank(),
                g.epsilon(),
                dtype_code(g.weight_dtype()),
                u32::from(numerical::rounds_to_bf16(g.precision())),
                scratch,
                scratch_bytes,
                parallel_flag(self.summation),
            )
        };
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)
    }
}

impl LowRankHyperConnectionExecutionBackend for RocmDeviceMemory {
    fn execute_low_rank_hyper_mix_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        weights: &LowRankHyperWeights<'_, Self::Allocation>,
        inject_weights: Option<DeviceAllocationView<'_, Self::Allocation>>,
        inject_outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
        geometry: LowRankHyperGeometry,
        mixed: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        self.low_rank_mix_rows(
            streams,
            weights,
            inject_weights.as_ref(),
            inject_outputs,
            &geometry,
            mixed,
        )
    }

    fn execute_low_rank_hyper_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        mut inject: Option<HyperInject<'_, Self::Allocation>>,
        geometry: LowRankHyperGeometry,
        mut mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.low_rank_mix(&streams, &weights, inject.as_mut(), &geometry, &mut mixed)
    }

    fn execute_low_rank_hyper_collapse(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        geometry: LowRankHyperGeometry,
        mut mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        self.low_rank_mix(&streams, &weights, None, &geometry, &mut mixed)
    }

    fn execute_low_rank_hyper_combine(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        block_output: DeviceAllocationView<'_, Self::Allocation>,
        inject: DeviceAllocationView<'_, Self::Allocation>,
        geometry: LowRankHyperGeometry,
        mut output: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        match validate_low_rank_combine(
            self.device.id(),
            &streams,
            &block_output,
            &inject,
            &geometry,
            &output,
        ) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let pointers = match (source(&streams), source(&block_output), source(&inject)) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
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
        // SAFETY: validated geometry proves the F32 bundle, block output, inject
        // coefficients and output spans on the bound device; the output is a unique
        // exclusive borrow. Owners survive launch and sync.
        let value = unsafe {
            ffi::atlas_hip_low_rank_hyper_combine_v1(
                pointers.0,
                streams.offset(),
                pointers.1,
                block_output.offset(),
                pointers.2,
                inject.offset(),
                geometry.streams(),
                geometry.hidden(),
                u32::from(numerical::rounds_to_bf16(geometry.precision())),
                y,
                offset,
            )
        };
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)
    }

    fn execute_low_rank_hyper_combine_mix(
        &mut self,
        streams: DeviceAllocationView<'_, Self::Allocation>,
        block_output: DeviceAllocationView<'_, Self::Allocation>,
        block_inject: DeviceAllocationView<'_, Self::Allocation>,
        combine_geometry: LowRankHyperGeometry,
        mut combined: DeviceAllocationViewMut<'_, Self::Allocation>,
        weights: LowRankHyperWeights<'_, Self::Allocation>,
        mut inject: Option<HyperInject<'_, Self::Allocation>>,
        geometry: LowRankHyperGeometry,
        mut mixed: DeviceAllocationViewMut<'_, Self::Allocation>,
    ) -> Result<(), BackendError> {
        // The fast mix does not fold the combine in: run it first, then the mix
        // as `execute_low_rank_hyper_mix` does, so a bundle's bits do not
        // depend on which entry it came through.
        if self.takes_fast_mix(&weights) {
            validate_low_rank_mix(
                self.device.id(),
                &combined.as_view(),
                &weights,
                inject.as_ref(),
                &geometry,
                &mixed,
            )?;
            self.execute_low_rank_hyper_combine(
                streams,
                block_output,
                block_inject,
                combine_geometry,
                combined.reborrow(),
            )?;
            return self.low_rank_mix(
                &combined.as_view(),
                &weights,
                inject.as_mut(),
                &geometry,
                &mut mixed,
            );
        }
        self.low_rank_combine_mix(
            [&streams, &block_output, &block_inject],
            &combine_geometry,
            &mut combined,
            &weights,
            inject.as_mut(),
            &geometry,
            &mut mixed,
        )
    }

    fn execute_low_rank_hyper_combine_rows(
        &mut self,
        streams: &[DeviceAllocationView<'_, Self::Allocation>],
        block_outputs: &[DeviceAllocationView<'_, Self::Allocation>],
        injects: &[DeviceAllocationView<'_, Self::Allocation>],
        geometry: LowRankHyperGeometry,
        outputs: &mut [DeviceAllocationViewMut<'_, Self::Allocation>],
    ) -> Result<(), BackendError> {
        let rows = streams.len();
        if rows == 0
            || block_outputs.len() != rows
            || injects.len() != rows
            || outputs.len() != rows
            || u32::try_from(rows).is_err()
        {
            return Err(BackendError::NumericalGeometry {
                primitive: NumericalPrimitive::LowRankHyperConnection,
                reason: NumericalGeometryFailure::SegmentCount,
            });
        }
        let mut pointers = [const { Vec::new() }; 3];
        let mut offsets = [const { Vec::new() }; 4];
        let (mut ys, mut y_offsets) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
        for (((x, block), inject), output) in streams
            .iter()
            .zip(block_outputs)
            .zip(injects)
            .zip(outputs.iter_mut())
        {
            validate_low_rank_combine(self.device.id(), x, block, inject, &geometry, output)?;
            for (i, view) in [x, block, inject].into_iter().enumerate() {
                pointers[i].push(source(view)?);
                offsets[i].push(view.offset());
            }
            y_offsets.push(output.offset());
            ys.push(destination(output)?);
        }
        offsets[3] = y_offsets;
        bind_device(self.ordinal)?;
        // SAFETY: each token is validated as `execute_low_rank_hyper_combine` validates one,
        // proving its F32 spans on the bound device; outputs are distinct exclusive borrows and
        // the pointer vectors outlive the call.
        let value = unsafe {
            ffi::atlas_hip_low_rank_hyper_combine_rows_v1(
                pointers[0].as_ptr(),
                offsets[0].as_ptr(),
                pointers[1].as_ptr(),
                offsets[1].as_ptr(),
                pointers[2].as_ptr(),
                offsets[2].as_ptr(),
                rows as u32,
                geometry.streams(),
                geometry.hidden(),
                u32::from(numerical::rounds_to_bf16(geometry.precision())),
                ys.as_ptr(),
                offsets[3].as_ptr(),
            )
        };
        status(Primitive::LowRankHyperConnection, Stage::Execute, value)
    }
}
