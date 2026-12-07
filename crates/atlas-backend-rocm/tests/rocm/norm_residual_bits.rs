//! The backend API borrows inputs and output disjointly, so an aliased output cannot be expressed
//! here; the kernels are elementwise after the reduction, which keeps in-place use safe.
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

trait NormMemory: RmsNormalizationExecutionBackend + ResidualExecutionBackend {
    fn read(&self, a: &Self::Allocation) -> Vec<u8>;
}
impl NormMemory for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
impl NormMemory for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}

fn rocm() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mantissa = ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            let exponent = ((state >> 20) % 9) as i32 - 4;
            mantissa * 2f32.powi(exponent)
        })
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn upload<B: NormMemory>(b: &mut B, data: &[u8]) -> B::Allocation {
    let mut a = ok(b.allocate_device_bytes(data.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, data));
    a
}

fn run_rms<B: NormMemory>(b: &mut B, x: &[f32], w: &[u8], dtype: StoredDType) -> Vec<f32> {
    let n = x.len() as u64;
    let mut input = upload(b, &f32_bytes(x));
    let mut weights = upload(b, w);
    ok(b.wait());
    let mut output = ok(b.allocate_device_bytes(n * 4));
    {
        let i = ok(DeviceAllocationView::new(&input, 0, n * 4));
        let w = ok(DeviceAllocationView::new(&weights, 0, weights.byte_len()));
        let o = ok(DeviceAllocationViewMut::new(&mut output, 0, n * 4));
        ok(b.execute_rms_normalization(i, w, n, dtype, 1e-6, o));
        ok(b.wait());
    }
    let result = decode(&b.read(&output));
    ok(b.release_device_allocation(&mut output));
    ok(b.release_device_allocation(&mut weights));
    ok(b.release_device_allocation(&mut input));
    result
}

fn run_residual<B: NormMemory>(b: &mut B, l: &[f32], r: &[f32]) -> Vec<f32> {
    let n = l.len() as u64;
    let mut left = upload(b, &f32_bytes(l));
    let mut right = upload(b, &f32_bytes(r));
    ok(b.wait());
    let mut output = ok(b.allocate_device_bytes(n * 4));
    {
        let lv = ok(DeviceAllocationView::new(&left, 0, n * 4));
        let rv = ok(DeviceAllocationView::new(&right, 0, n * 4));
        let o = ok(DeviceAllocationViewMut::new(&mut output, 0, n * 4));
        ok(b.execute_residual_add(lv, rv, n, o));
        ok(b.wait());
    }
    let result = decode(&b.read(&output));
    ok(b.release_device_allocation(&mut output));
    ok(b.release_device_allocation(&mut right));
    ok(b.release_device_allocation(&mut left));
    result
}

fn assert_same_bits(label: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{index}]: rocm {a:e} cpu {e:e}"
        );
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_rms_is_bit_identical_to_the_cpu_reference_across_lengths() {
    let mut gpu = rocm();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    for n in [1usize, 127, 128, 129, 4096, 40000] {
        let x = values(n, 11 + n as u64);
        let weights = values(n, 97 + n as u64);
        let f32_weights = f32_bytes(&weights);
        let bf16_weights: Vec<u8> = weights
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        for (dtype, w) in [
            (StoredDType::F32, &f32_weights),
            (StoredDType::Bf16, &bf16_weights),
        ] {
            let expected = run_rms(&mut cpu, &x, w, dtype);
            let actual = run_rms(&mut gpu, &x, w, dtype);
            assert_same_bits(&format!("rms {dtype:?} n={n}"), &actual, &expected);
        }
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_residual_is_bit_identical_to_the_cpu_reference_across_lengths() {
    let mut gpu = rocm();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    for n in [1usize, 257, 4096, 40000] {
        let l = values(n, 5 + n as u64);
        let r = values(n, 71 + n as u64);
        let expected = run_residual(&mut cpu, &l, &r);
        let actual = run_residual(&mut gpu, &l, &r);
        assert_same_bits(&format!("residual n={n}"), &actual, &expected);
    }
}
