use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn allocation(b: &mut ReferenceDeviceMemory, v: &[f32]) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(v.len() as u64 * 4));
    ok(b.populate_device_allocation_from_host(&mut a, 0, &bytes(v)));
    a
}
#[test]
fn silu_multiply_and_scale_match_literal_outputs_without_fusion() {
    let mut b = ReferenceDeviceMemory::new();
    let mut x = allocation(&mut b, &[0., 1., -1., 20.]);
    let mut up = allocation(&mut b, &[2., 3., -4., -20.]);
    let mut y = allocation(&mut b, &[99.; 4]);
    ok(b.execute_silu(
        ok(DeviceAllocationView::new(&x, 0, 16)),
        4,
        10.,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
    ));
    ok(b.synchronize_silu());
    let v = ok(b.read_allocation_bytes(&y, 0, 16));
    for (a, e) in v
        .as_chunks::<4>()
        .0
        .iter()
        .zip([0., 0.7310586, -0.26894143, 9.999546])
    {
        assert!((f32::from_le_bytes(*a) - e).abs() < 1e-6);
    }
    let mut z = allocation(&mut b, &[99.; 4]);
    ok(b.execute_multiply(
        ok(DeviceAllocationView::new(&y, 0, 16)),
        ok(DeviceAllocationView::new(&up, 0, 16)),
        4,
        10.,
        ok(DeviceAllocationViewMut::new(&mut z, 0, 16)),
    ));
    ok(b.synchronize_multiply());
    ok(b.execute_scale(
        ok(DeviceAllocationView::new(&z, 0, 16)),
        4,
        0.5,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
    ));
    ok(b.synchronize_scale());
    for (a, e) in ok(b.read_allocation_bytes(&y, 0, 16))
        .as_chunks::<4>()
        .0
        .iter()
        .zip([0., 1.0965879, 0.53788286, -49.99773])
    {
        assert!((f32::from_le_bytes(*a) - e).abs() < 1e-5);
    }
    for a in [&mut x, &mut up, &mut y, &mut z] {
        ok(b.release_device_allocation(a));
    }
}
#[test]
fn invalid_pointwise_parameters_and_spans_preserve_output() {
    let mut b = ReferenceDeviceMemory::new();
    let mut x = allocation(&mut b, &[1.]);
    let mut y = allocation(&mut b, &[99.]);
    for (n, limit) in [(0, 0.), (u64::MAX, 0.), (1, -1.), (1, f32::NAN), (2, 0.)] {
        assert!(
            b.execute_silu(
                ok(DeviceAllocationView::new(&x, 0, 4)),
                n,
                limit,
                ok(DeviceAllocationViewMut::new(&mut y, 0, 4))
            )
            .is_err()
        );
    }
    assert_eq!(ok(b.read_allocation_bytes(&y, 0, 4)), bytes(&[99.]));
    ok(b.release_device_allocation(&mut y));
    ok(b.release_device_allocation(&mut x));
}
