#[path = "support/numerical.rs"]
mod support;
use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;
#[test]
fn residual_add_preserves_both_inputs_and_exact_output() {
    let mut b = ReferenceDeviceMemory::new();
    let x = allocation(&mut b, &bytes(&[1., -2., 3., 4.]));
    let z = allocation(&mut b, &bytes(&[2., 1., -3., 0.5]));
    let mut y = allocation(&mut b, &[0; 16]);
    ok(b.execute_residual_add(
        ok(DeviceAllocationView::new(&x, 0, 16)),
        ok(DeviceAllocationView::new(&z, 0, 16)),
        4,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
    ));
    ok(b.synchronize_residual());
    assert_eq!(
        ok(b.read_allocation_bytes(&y, 0, 16)),
        bytes(&[3., -1., 0., 4.5])
    );
    assert_eq!(
        ok(b.read_allocation_bytes(&x, 0, 16)),
        bytes(&[1., -2., 3., 4.])
    );
}
