use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn values(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 250.0 - 4.0
        })
        .collect()
}

fn run<B: CompressorPoolExecutionBackend>(
    b: &mut B,
    shape: (u64, u64),
    dtype: StoredDType,
    inputs: (&[f32], &[f32], &[f32]),
    read: impl Fn(&B, &B::Allocation) -> Vec<u8>,
) -> Vec<f32> {
    let g = ok(CompressorPoolGeometry::new(shape.0, shape.1, dtype));
    let mut upload = |data: Vec<u8>| {
        let mut a = ok(b.allocate_device_bytes(data.len() as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &data));
        a
    };
    let va = upload(bytes(inputs.0));
    let sa = upload(bytes(inputs.1));
    let ba = if dtype == StoredDType::Bf16 {
        upload(bf16_bytes(inputs.2))
    } else {
        upload(bytes(inputs.2))
    };
    ok(b.synchronize_device_transfers());
    let mut y = ok(b.allocate_device_bytes(g.output_bytes()));
    ok(b.execute_compressor_pool(
        ok(DeviceAllocationView::new(&va, 0, g.value_bytes())),
        ok(DeviceAllocationView::new(&sa, 0, g.value_bytes())),
        ok(DeviceAllocationView::new(&ba, 0, g.bias_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    ));
    ok(b.synchronize_compressor_pool());
    read(b, &y)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_compressor_pool_matches_cpu() {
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
    let mut worst = 0.0_f32;
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        for (ratio, width, spread) in [
            (4_u64, 8_u64, false),
            (4, 8, true),
            (3, 5, false),
            (128, 512, false),
            (128, 512, true),
        ] {
            let n = (ratio * width) as usize;
            let (v, mut s, a) = (values(1, n), values(2, n), values(3, n));
            if spread {
                for c in 0..width as usize {
                    s[(ratio as usize - 1) * width as usize + c] += 80.0;
                }
            }
            let expected = run(&mut cpu, (ratio, width), dtype, (&v, &s, &a), |b, a| {
                ok(b.read_allocation_bytes(a, 0, a.byte_len()))
            });
            let actual = run(&mut gpu, (ratio, width), dtype, (&v, &s, &a), |b, a| {
                ok(b.read_allocation_bytes(a, 0, a.byte_len()))
            });
            assert_eq!(actual.len(), expected.len());
            for (x, y) in actual.iter().zip(&expected) {
                // NaN fails: only a true `<=` passes.
                assert!(
                    (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                    "{dtype:?} {ratio}x{width}: {x} vs {y}"
                );
                worst = worst.max((x - y).abs() / (1.0 + y.abs()));
                compared += 1;
            }
        }
    }
    println!("worst relative compressor pool difference: {worst:e}");
    assert_eq!(compared, 2 * (8 + 8 + 5 + 512 + 512));
}
