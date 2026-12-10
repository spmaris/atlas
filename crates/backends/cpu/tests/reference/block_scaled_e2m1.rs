use crate::support::{allocation, bytes, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

fn v(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn run(
    cols: u64,
    rows: u64,
    lengths: [usize; 3],
    p: ActivationPrecision,
) -> Result<Vec<f32>, BackendError> {
    let mut b = ReferenceDeviceMemory::new();
    let x = allocation(&mut b, &bytes(&vec![1.0; cols as usize]));
    let codes = allocation(&mut b, &vec![0x22; lengths[0]]);
    let scales = allocation(&mut b, &vec![0x38; lengths[1]]);
    let ts = allocation(&mut b, &bytes(&[1.0]));
    let mut out = allocation(&mut b, &vec![0; lengths[2]]);
    let n = out.byte_len();
    let view = ok(DeviceAllocationViewMut::new(&mut out, 0, n));
    b.execute_block_scaled_e2m1_linear(v(&x), v(&codes), v(&scales), v(&ts), cols, rows, p, view)?;
    ok(b.wait());
    Ok(floats(&ok(b.read_allocation_bytes(&out, 0, n))))
}

#[test]
fn executes_one_block_row() {
    // 16 columns of code 2 (1.0) times x = 1.0, scale 1.0: 16.0 per row.
    let y = ok(run(16, 2, [16, 2, 8], ActivationPrecision::Bf16));
    assert_eq!(y, [16.0, 16.0]);
}

#[test]
fn refuses_k_not_multiple_of_16() {
    let r = run(24, 1, [12, 2, 4], ActivationPrecision::F32);
    assert!(matches!(
        r,
        Err(BackendError::NumericalGeometry {
            primitive: NumericalPrimitive::BlockScaledE2m1Linear,
            reason: NumericalGeometryFailure::Block,
        })
    ));
}

#[test]
fn refuses_wrong_byte_lengths() {
    for lengths in [[15, 2, 8], [16, 1, 8], [16, 2, 4]] {
        let r = run(16, 2, lengths, ActivationPrecision::F32);
        assert!(
            matches!(r, Err(BackendError::NumericalSpan { .. })),
            "{lengths:?}"
        );
    }
}
