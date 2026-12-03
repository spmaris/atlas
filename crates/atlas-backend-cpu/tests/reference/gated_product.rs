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
fn read(b: &ReferenceDeviceMemory, a: &ReferenceAllocation, n: usize) -> Vec<u32> {
    ok(b.read_allocation_bytes(a, 0, n as u64 * 4))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c).to_bits())
        .collect()
}
#[test]
fn the_fused_gated_product_is_bit_equal_to_the_three_staged_primitives() {
    let gate = [0., 1., -1., 20., -20., 0.5, 3.25, -0.0, 7.5, 2.];
    let up = [3., -2., 0., 25., -25., 0.1, -7.77, 5., 1e-3, 0.333_333_34];
    let n = gate.len();
    let bytes_len = n as u64 * 4;
    let mut b = ReferenceDeviceMemory::new();
    let mut g = allocation(&mut b, &gate);
    let mut u = allocation(&mut b, &up);
    let mut silu = allocation(&mut b, &vec![9.; n]);
    let mut product = allocation(&mut b, &vec![9.; n]);
    let mut staged = allocation(&mut b, &vec![9.; n]);
    let mut fused = allocation(&mut b, &vec![9.; n]);
    // 0.1 is not exactly representable; 1e30 overflows products to infinity.
    for limit in [0., 2., 10.] {
        for scale in [None, Some(0.1_f32), Some(-1.5), Some(0.), Some(1e30)] {
            ok(b.execute_silu(
                ok(DeviceAllocationView::new(&g, 0, bytes_len)),
                n as u64,
                limit,
                ok(DeviceAllocationViewMut::new(&mut silu, 0, bytes_len)),
            ));
            ok(b.synchronize_silu());
            ok(b.execute_multiply(
                ok(DeviceAllocationView::new(&silu, 0, bytes_len)),
                ok(DeviceAllocationView::new(&u, 0, bytes_len)),
                n as u64,
                limit,
                ok(DeviceAllocationViewMut::new(&mut product, 0, bytes_len)),
            ));
            ok(b.synchronize_multiply());
            let expected_source = match scale {
                Some(s) => {
                    ok(b.execute_scale(
                        ok(DeviceAllocationView::new(&product, 0, bytes_len)),
                        n as u64,
                        s,
                        ok(DeviceAllocationViewMut::new(&mut staged, 0, bytes_len)),
                    ));
                    ok(b.synchronize_scale());
                    &staged
                }
                None => &product,
            };
            let expected = read(&b, expected_source, n);
            ok(b.execute_gated_product(
                ok(DeviceAllocationView::new(&g, 0, bytes_len)),
                ok(DeviceAllocationView::new(&u, 0, bytes_len)),
                n as u64,
                limit,
                scale,
                ok(DeviceAllocationViewMut::new(&mut fused, 0, bytes_len)),
            ));
            ok(b.synchronize_gated_product());
            assert_eq!(
                read(&b, &fused, n),
                expected,
                "limit {limit} scale {scale:?}"
            );
        }
    }
    for a in [
        &mut g,
        &mut u,
        &mut silu,
        &mut product,
        &mut staged,
        &mut fused,
    ] {
        ok(b.release_device_allocation(a));
    }
}
#[test]
fn invalid_gated_product_parameters_and_spans_preserve_the_output() {
    let mut b = ReferenceDeviceMemory::new();
    let mut g = allocation(&mut b, &[1., 2.]);
    let mut short = allocation(&mut b, &[1.]);
    let mut y = allocation(&mut b, &[99., 99.]);
    for (limit, scale, up_is_short) in [
        (-1., None, false),
        (f32::NAN, None, false),
        (0., Some(f32::NAN), false),
        (0., Some(f32::INFINITY), false),
        (0., None, true),
    ] {
        let up = if up_is_short { &short } else { &g };
        let up_bytes = if up_is_short { 4 } else { 8 };
        assert!(
            b.execute_gated_product(
                ok(DeviceAllocationView::new(&g, 0, 8)),
                ok(DeviceAllocationView::new(up, 0, up_bytes)),
                2,
                limit,
                scale,
                ok(DeviceAllocationViewMut::new(&mut y, 0, 8)),
            )
            .is_err()
        );
    }
    assert_eq!(
        read(&b, &y, 2),
        bytes(&[99., 99.])
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c).to_bits())
            .collect::<Vec<_>>()
    );
    for a in [&mut g, &mut short, &mut y] {
        ok(b.release_device_allocation(a));
    }
}
