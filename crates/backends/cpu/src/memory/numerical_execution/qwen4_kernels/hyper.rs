use super::*;
use crate::qwen4::{HyperDims, combine, mix};

fn dims(g: &LowRankHyperGeometry) -> Result<HyperDims, BackendError> {
    let (streams, hidden, rank) = match (
        usize_of(g.streams()),
        usize_of(g.hidden()),
        usize_of(g.rank()),
    ) {
        (Ok(s), Ok(h), Ok(r)) => (s, h, r),
        (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
    };
    Ok(HyperDims {
        streams,
        hidden,
        rank,
        epsilon: g.epsilon(),
    })
}

impl ReferenceDeviceMemory {
    fn low_rank_mix(
        &mut self,
        streams: &DeviceAllocationView<'_, ReferenceAllocation>,
        weights: &LowRankHyperWeights<'_, ReferenceAllocation>,
        inject: Option<&mut HyperInject<'_, ReferenceAllocation>>,
        g: &LowRankHyperGeometry,
        mixed: &mut DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError> {
        match qwen4::validate_low_rank_mix(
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
        let dtype = g.weight_dtype();
        let x = match read_f32(streams) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let norm = match read_f32_weights(&weights.norm, dtype) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let (down, up) = match (
            read_matrix(&weights.down, weights.down_scale.as_ref(), dtype),
            read_matrix(&weights.up, weights.up_scale.as_ref(), dtype),
        ) {
            (Ok(d), Ok(u)) => (d, u),
            (Err(e), _) | (_, Err(e)) => return Err(e),
        };
        let inject_weights = match inject.as_deref() {
            Some(site) => match read_weights(&site.weights, dtype) {
                Ok(v) => Some(v),
                Err(e) => return Err(e),
            },
            None => None,
        };
        let d = match dims(g) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = mixed.allocation_mut().serial;
        let offset = mixed.offset();
        let bytes = mixed.length();
        let primitive = Primitive::LowRankHyperConnection;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let (out, coefficients) = mix(
            d,
            &x,
            &norm,
            down,
            up,
            inject_weights,
            rounding(g.precision()),
            self.summation,
        );
        match write_f32(mixed, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        if let Some(site) = inject {
            match write_f32(&mut site.output, &coefficients) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}

impl LowRankHyperConnectionExecutionBackend for ReferenceDeviceMemory {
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
        match qwen4::validate_low_rank_combine(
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
        let (x, block, coefficients) = match (
            read_f32(&streams),
            read_f32(&block_output),
            read_f32(&inject),
        ) {
            (Ok(x), Ok(b), Ok(c)) => (x, b, c),
            (Err(e), ..) | (_, Err(e), _) | (_, _, Err(e)) => return Err(e),
        };
        let d = match dims(&geometry) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let serial = output.allocation_mut().serial;
        let offset = output.offset();
        let bytes = output.length();
        let primitive = Primitive::LowRankHyperConnection;
        match self.numerical_begin(primitive, Stage::Execute, Some(serial), offset, bytes) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let out = combine(d, &x, &block, &coefficients, rounding(geometry.precision()));
        match write_f32(&mut output, &out) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.numerical_finish(primitive, Stage::Execute, Some(serial), offset, bytes)
    }
}
