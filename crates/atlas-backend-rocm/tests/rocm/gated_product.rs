use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn upload(b: &mut RocmDeviceMemory, v: &[f32]) -> RocmAllocation {
    let raw = bytes(v);
    let mut a = ok(b.allocate_device_bytes(raw.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, &raw));
    a
}
fn read(b: &RocmDeviceMemory, a: &RocmAllocation, n: usize) -> Vec<u32> {
    ok(b.read_allocation_bytes(a, 0, n as u64 * 4))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c).to_bits())
        .collect()
}
/// The fused launch must equal the three staged launches bit for bit on the device itself, across
/// several thread blocks, with and without clamp and scale.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_gated_product_is_bit_equal_to_the_staged_primitives() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let mut b = ok(RocmDeviceMemory::open(device));
    for count in [1_usize, 255, 257, 4096 * 3 + 5] {
        let gate: Vec<f32> = (0..count)
            .map(|i| ((i * 37 % 101) as f32 - 50.) * 0.21)
            .collect();
        let up: Vec<f32> = (0..count)
            .map(|i| ((i * 53 % 97) as f32 - 48.) * 0.17)
            .collect();
        let len = count as u64 * 4;
        let n = count as u64;
        let mut g = upload(&mut b, &gate);
        let mut u = upload(&mut b, &up);
        ok(b.synchronize_device_transfers());
        let mut silu = ok(b.allocate_device_bytes(len));
        let mut product = ok(b.allocate_device_bytes(len));
        let mut scaled = ok(b.allocate_device_bytes(len));
        let mut fused = ok(b.allocate_device_bytes(len));
        for limit in [0., 3.] {
            for scale in [None, Some(0.1_f32), Some(-1.5)] {
                ok(b.execute_silu(
                    ok(DeviceAllocationView::new(&g, 0, len)),
                    n,
                    limit,
                    ok(DeviceAllocationViewMut::new(&mut silu, 0, len)),
                ));
                ok(b.synchronize_silu());
                ok(b.execute_multiply(
                    ok(DeviceAllocationView::new(&silu, 0, len)),
                    ok(DeviceAllocationView::new(&u, 0, len)),
                    n,
                    limit,
                    ok(DeviceAllocationViewMut::new(&mut product, 0, len)),
                ));
                ok(b.synchronize_multiply());
                let expected = match scale {
                    Some(s) => {
                        ok(b.execute_scale(
                            ok(DeviceAllocationView::new(&product, 0, len)),
                            n,
                            s,
                            ok(DeviceAllocationViewMut::new(&mut scaled, 0, len)),
                        ));
                        ok(b.synchronize_scale());
                        read(&b, &scaled, count)
                    }
                    None => read(&b, &product, count),
                };
                ok(b.execute_gated_product(
                    ok(DeviceAllocationView::new(&g, 0, len)),
                    ok(DeviceAllocationView::new(&u, 0, len)),
                    n,
                    limit,
                    scale,
                    ok(DeviceAllocationViewMut::new(&mut fused, 0, len)),
                ));
                ok(b.synchronize_gated_product());
                assert_eq!(
                    read(&b, &fused, count),
                    expected,
                    "count {count} limit {limit} scale {scale:?}"
                );
            }
        }
        for a in [
            &mut g,
            &mut u,
            &mut silu,
            &mut product,
            &mut scaled,
            &mut fused,
        ] {
            ok(b.release_device_allocation(a));
        }
    }
}
