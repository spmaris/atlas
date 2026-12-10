use super::*;
use atlas_backend::implementer::qwen4::{validate_low_rank_combine, validate_low_rank_mix};

fn dtype_code(dtype: StoredDType) -> u32 {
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
        let width = g.streams().saturating_mul(g.hidden());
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
}

impl LowRankHyperConnectionExecutionBackend for RocmDeviceMemory {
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
}
