use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
trait TestBackend:
    LinearExecutionBackend + SiluExecutionBackend + MultiplyExecutionBackend + ScaleExecutionBackend
{
    fn read(&self, a: &Self::Allocation) -> Vec<u8>;
}
impl TestBackend for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
impl TestBackend for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
fn evaluate<B: TestBackend>(b: &mut B) -> (Vec<Vec<u8>>, u64) {
    let mut allocations = vec![];
    let mut count = 0;
    for data in [
        bytes(&[1., 2.]),
        bytes(&[1., 0., 0., -1., 1., 1.]),
        bytes(&[2., 0., 0., 1., 1., 1.]),
        bytes(&[1., 2., 3., -1., 1., 0.]),
    ] {
        count += data.len() as u64;
        let mut a = ok(b.allocate_device_bytes(data.len() as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &data));
        allocations.push(a);
    }
    ok(b.synchronize_device_transfers());
    let mut gate = ok(b.allocate_device_bytes(12));
    let mut up = ok(b.allocate_device_bytes(12));
    let mut silu = ok(b.allocate_device_bytes(12));
    let mut product = ok(b.allocate_device_bytes(12));
    let mut down = ok(b.allocate_device_bytes(8));
    let mut scaled = ok(b.allocate_device_bytes(8));
    for (index, output) in [(1, &mut gate), (2, &mut up)] {
        ok(b.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&allocations[0], 0, 8)),
            ok(DeviceAllocationView::new(&allocations[index], 0, 24)),
            2,
            3,
            StoredDType::F32,
            ok(DeviceAllocationViewMut::new(output, 0, 12)),
        ));
        ok(b.synchronize_linear_execution());
    }
    ok(b.execute_silu(
        ok(DeviceAllocationView::new(&gate, 0, 12)),
        3,
        2.,
        ok(DeviceAllocationViewMut::new(&mut silu, 0, 12)),
    ));
    ok(b.synchronize_silu());
    ok(b.execute_multiply(
        ok(DeviceAllocationView::new(&silu, 0, 12)),
        ok(DeviceAllocationView::new(&up, 0, 12)),
        3,
        2.,
        ok(DeviceAllocationViewMut::new(&mut product, 0, 12)),
    ));
    ok(b.synchronize_multiply());
    ok(b.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&product, 0, 12)),
        ok(DeviceAllocationView::new(&allocations[3], 0, 24)),
        3,
        2,
        StoredDType::F32,
        ok(DeviceAllocationViewMut::new(&mut down, 0, 8)),
    ));
    ok(b.synchronize_linear_execution());
    ok(b.execute_scale(
        ok(DeviceAllocationView::new(&down, 0, 8)),
        2,
        0.25,
        ok(DeviceAllocationViewMut::new(&mut scaled, 0, 8)),
    ));
    ok(b.synchronize_scale());
    let mut results = vec![];
    for a in [
        &mut gate,
        &mut up,
        &mut silu,
        &mut product,
        &mut down,
        &mut scaled,
    ] {
        count += a.byte_len() * 2;
        results.push(b.read(a));
        ok(b.release_device_allocation(a));
    }
    for mut a in allocations {
        ok(b.release_device_allocation(&mut a));
    }
    (results, count)
}
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_expert_stages_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let started = std::time::Instant::now();
    let expected = evaluate(&mut ReferenceDeviceMemory::new()).0;
    let mut b = ok(RocmDeviceMemory::open(device));
    let (actual, count) = evaluate(&mut b);
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        for (a, e) in a.as_chunks::<4>().0.iter().zip(e.as_chunks::<4>().0.iter()) {
            let a = f32::from_le_bytes(*a);
            let e = f32::from_le_bytes(*e);
            assert!(
                (a - e).abs() <= 2e-6 * (1. + e.abs()),
                "stage {index}: {a} vs {e}"
            );
        }
    }
    println!(
        "expert bytes_processed={count} elapsed_us={}",
        started.elapsed().as_micros()
    );
}

/// The pointwise kernels run one thread per element: lengths that are not a multiple of the block
/// size, and several blocks, must match the CPU. Multiply and scale have no transcendental and are
/// bit-identical (clamped and unclamped); SiLU goes through `expf`.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_pointwise_stages_match_cpu_across_several_thread_blocks() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    for count in [1_u64, 255, 256, 257, 1000, 4096 * 3 + 5] {
        let left: Vec<f32> = (0..count)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.21)
            .collect();
        let right: Vec<f32> = (0..count)
            .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.17)
            .collect();
        let (g, c) = (
            pointwise(&mut gpu, &left, &right),
            pointwise(&mut cpu, &left, &right),
        );
        for (stage, (a, e)) in g.iter().zip(&c).enumerate() {
            for (index, (a, e)) in a.iter().zip(e).enumerate() {
                if stage == 0 {
                    assert!(
                        (a - e).abs() <= 2e-6 * (1. + e.abs()),
                        "silu {count}[{index}]"
                    );
                } else {
                    assert_eq!(a.to_bits(), e.to_bits(), "stage {stage} {count}[{index}]");
                }
            }
        }
    }
}
fn pointwise<B: TestBackend>(b: &mut B, left: &[f32], right: &[f32]) -> Vec<Vec<f32>> {
    let count = left.len() as u64;
    let byte_len = count * 4;
    let mut upload = |data: &[f32]| {
        let raw = bytes(data);
        let mut a = ok(b.allocate_device_bytes(raw.len() as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &raw));
        a
    };
    let (mut l, mut r) = (upload(left), upload(right));
    ok(b.synchronize_device_transfers());
    let mut outputs = vec![];
    for _ in 0..4 {
        outputs.push(ok(b.allocate_device_bytes(byte_len)));
    }
    ok(b.execute_silu(
        ok(DeviceAllocationView::new(&l, 0, byte_len)),
        count,
        7.,
        ok(DeviceAllocationViewMut::new(&mut outputs[0], 0, byte_len)),
    ));
    ok(b.synchronize_silu());
    for (index, clamp) in [(1, 0.), (2, 3.)] {
        ok(b.execute_multiply(
            ok(DeviceAllocationView::new(&l, 0, byte_len)),
            ok(DeviceAllocationView::new(&r, 0, byte_len)),
            count,
            clamp,
            ok(DeviceAllocationViewMut::new(
                &mut outputs[index],
                0,
                byte_len,
            )),
        ));
        ok(b.synchronize_multiply());
    }
    ok(b.execute_scale(
        ok(DeviceAllocationView::new(&l, 0, byte_len)),
        count,
        0.25,
        ok(DeviceAllocationViewMut::new(&mut outputs[3], 0, byte_len)),
    ));
    ok(b.synchronize_scale());
    let mut results = vec![];
    for a in outputs.iter_mut() {
        results.push(
            b.read(a)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
        ok(b.release_device_allocation(a));
    }
    ok(b.release_device_allocation(&mut l));
    ok(b.release_device_allocation(&mut r));
    results
}
