//! Execution of one stored projection, FP8 pair or dense matrix.

use atlas_backend::LinearExecutionBackend;
use atlas_core::Fp8BlockEdge;

use super::*;

/// Finds the stored tensor of a role with an element or byte count.
type Locate<'a> = &'a dyn Fn(TensorRole, u64) -> Result<Located, RuntimeError>;

/// Checks the tensors of a projection of `calls` equal row blocks: an FP8 pair
/// if there is a scale role, a dense matrix if not. `locate` takes the bytes of
/// a tensor, `matrix` its elements.
pub(super) fn stored_projection(
    (weight, scale): (TensorRole, Option<TensorRole>),
    (geometry, calls): (BlockScaledFp8Geometry, u64),
    (locate, matrix): (Locate<'_>, Locate<'_>),
    operation: usize,
) -> Result<Projection, RuntimeError> {
    // One FP8 code is one byte, so these are also the elements.
    let elements = match geometry.weight_bytes().checked_mul(calls) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    let scale = match scale {
        Some(role) => {
            let bytes = match geometry.scale_bytes().checked_mul(calls) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            match locate(role, bytes) {
                Ok(v) => Some(v.id),
                Err(e) => return Err(e),
            }
        }
        None => None,
    };
    let stored = if scale.is_some() {
        locate(weight, elements)
    } else {
        matrix(weight, elements)
    };
    let stored = match stored {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let weight_bytes = match stored.dtype.storage_bits(geometry.weight_bytes()) {
        Some(bits) => bits / 8,
        None => return Err(contract(operation)),
    };
    Ok(Projection {
        weight: stored.id,
        scale,
        dtype: stored.dtype,
        geometry,
        weight_bytes,
        calls,
    })
}

/// Runs `linear.calls` products over consecutive row blocks
/// of the stored weight and scales. Call `i` reads weight bytes
/// `[i * weight_bytes, (i + 1) * weight_bytes)`, the scale rows that start at
/// `i * scale_bytes` (aligned because every block holds a whole number of
/// rows of scale blocks; a dense matrix has none), input bytes `[i * input_bytes, (i + 1) * input_bytes)`
/// and writes `out_features` F32 values at output offset `i * output_bytes`.
/// Each call is timed on its own; the caller synchronizes once afterwards.
#[allow(
    clippy::too_many_arguments,
    reason = "explicit borrowed stores keep the backend borrow disjoint from the views"
)]
pub(super) fn projection_calls<B: BlockScaledFp8LinearBackend + LinearExecutionBackend>(
    memory: &mut B,
    weights: &DeviceStore<B::Allocation>,
    group: WeightGroupId,
    device: atlas_backend::DeviceId,
    linear: &Projection,
    input: (&B::Allocation, u64),
    activation_scales: Option<(&B::Allocation, u64)>,
    output: &mut B::Allocation,
    operation: usize,
    measurements: &mut crate::observability::ExecutionMeasurements,
) -> Result<(), RuntimeError> {
    let g = linear.geometry;
    let (weight_total, scale_total) = match (
        linear.weight_bytes.checked_mul(linear.calls),
        g.scale_bytes().checked_mul(linear.calls),
    ) {
        (Some(w), Some(s)) => (w, s),
        _ => return Err(contract(operation)),
    };
    let weight = match weight_span(
        weights,
        group,
        linear.weight,
        weight_total,
        device,
        operation,
    ) {
        Ok(v) => v,
        Err(e) => return Err(e),
    };
    let scale = match linear.scale {
        Some(id) => match weight_span(weights, group, id, scale_total, device, operation) {
            Ok(v) => Some(v),
            Err(e) => return Err(e),
        },
        None => None,
    };
    for call in 0..linear.calls {
        let x = match view(input, call * g.input_bytes(), g.input_bytes(), operation) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let w = match view(
            weight,
            call * linear.weight_bytes,
            linear.weight_bytes,
            operation,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let s = match scale {
            Some(scale) => match view(scale, call * g.scale_bytes(), g.scale_bytes(), operation) {
                Ok(v) => Some(v),
                Err(e) => return Err(e),
            },
            None => None,
        };
        let out = match DeviceAllocationViewMut::new(
            &mut *output,
            call * g.output_bytes(),
            g.output_bytes(),
        ) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let a = match activation_scales {
            Some(scales) => {
                match view(
                    scales,
                    call * g.activation_scale_bytes(),
                    g.activation_scale_bytes(),
                    operation,
                ) {
                    Ok(v) => Some(v),
                    Err(e) => return Err(e),
                }
            }
            None => None,
        };
        let (columns, rows) = (g.in_features(), g.out_features());
        let started = Instant::now();
        let result = match (s, a) {
            (Some(s), Some(a)) => memory
                .execute_block_scaled_fp8_linear_with_activation_scales_to_f32(x, a, w, s, g, out),
            (Some(s), None) => memory.execute_block_scaled_fp8_linear_to_f32(x, w, s, g, out),
            // Dense products take one activation scale per 128 columns.
            (None, Some(_)) if g.block_edge() != Fp8BlockEdge::Edge128 => {
                return Err(contract(operation));
            }
            (None, Some(a)) => memory.execute_linear_with_activation_scales_to_f32(
                x,
                a,
                w,
                columns,
                rows,
                linear.dtype,
                out,
            ),
            (None, None) => memory.execute_linear_to_f32(x, w, columns, rows, linear.dtype, out),
        };
        add_execution(measurements, started);
        match result {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
    }
    Ok(())
}
