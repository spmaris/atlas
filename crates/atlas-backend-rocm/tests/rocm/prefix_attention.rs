use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn values(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 500.0 - 2.0
        })
        .collect()
}

fn run<B: PrefixAttentionExecutionBackend>(
    b: &mut B,
    shape: (u64, u64, u64),
    q: &[f32],
    k: &[f32],
    v: &[f32],
    read: impl Fn(&B, &B::Allocation) -> Vec<u8>,
) -> Vec<u8> {
    let g = ok(PrefixAttentionGeometry::new(shape.0, shape.1, shape.2));
    let mut upload = |data: &[f32]| {
        let data = bytes(data);
        let mut a = ok(b.allocate_device_bytes(data.len() as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &data));
        a
    };
    let (qa, ka, va) = (upload(q), upload(k), upload(v));
    ok(b.synchronize_device_transfers());
    let mut y = ok(b.allocate_device_bytes(g.query_bytes()));
    ok(b.execute_prefix_attention(
        ok(DeviceAllocationView::new(&qa, 0, g.query_bytes())),
        ok(DeviceAllocationView::new(&ka, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&va, 0, g.plane_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.query_bytes())),
    ));
    ok(b.synchronize_prefix_attention());
    read(b, &y)
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_prefix_attention_matches_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 20);
    let mut compared = 0;
    for (heads, dim, keys) in [
        (2_u64, 2_u64, 1_u64),
        (4, 8, 1),
        (2, 2, 2),
        (3, 4, 5),
        (1, 3, 9),
        (4, 8, 33),
    ] {
        let row = (heads * dim) as usize;
        let n = keys as usize;
        let (q, k, v) = (values(1, row), values(2, row * n), values(3, row * n));
        let expected = run(&mut cpu, (heads, dim, keys), &q, &k, &v, |b, a| {
            ok(b.read_allocation_bytes(a, 0, a.byte_len()))
        });
        let actual = run(&mut gpu, (heads, dim, keys), &q, &k, &v, |b, a| {
            ok(b.read_allocation_bytes(a, 0, a.byte_len()))
        });
        assert_eq!(actual.len(), expected.len());
        if keys == 1 {
            assert_eq!(actual, expected, "one key is bit exact");
        }
        for (x, y) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
        {
            let x = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
            let y = f32::from_le_bytes([y[0], y[1], y[2], y[3]]);
            // NaN fails: only a true `<=` passes.
            assert!(
                (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                "{heads}x{dim} keys {keys}: {x} vs {y}"
            );
            compared += 1;
        }
    }
    assert_eq!(compared, 4 + 32 + 4 + 12 + 3 + 32);
}
