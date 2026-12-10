use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;

#[test]
fn async_f32_readback_matches_the_blocking_readback_and_rejects_a_wrong_output_length() {
    let mut b = ReferenceDeviceMemory::new();
    let y = allocation(&mut b, &bytes(&[-0.5, 4.25, 1.0, 4.25]));
    let mut blocking = [0.0_f32; 4];
    ok(b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 16)), &mut blocking));
    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 4));
    let mut out = [0.0_f32; 4];
    ok(b.finish_read_f32(pending, &mut out));
    assert_eq!(out.map(f32::to_bits), blocking.map(f32::to_bits));

    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 4));
    assert!(b.finish_read_f32(pending, &mut [0.0; 3]).is_err());
    assert!(
        b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 4)
            .is_err()
    );
    assert!(
        b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 0)
            .is_err()
    );
}
