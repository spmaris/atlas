//! Shared helpers of the Qwen4 kernel tests: both backends run the same
//! generic body and their output bytes are compared.
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

pub trait Dev: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8>;
}
impl Dev for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}
impl Dev for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}

pub fn open_gpu() -> RocmDeviceMemory {
    let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
        Ok(v) => ok(v.parse::<u32>()),
        Err(_) => 0,
    };
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

/// Held by a test that reads `flow_early_gates_engaged`: the count is per process, so another such test would add to it.
pub fn early_gate_count() -> std::sync::MutexGuard<'static, ()> {
    static COUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match COUNT.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Held by the tests that launch grouped attention sequences or read launch counts: the launch profile is per
/// process, so another such test would add to or clear the counts.
pub fn sequence_launches() -> std::sync::MutexGuard<'static, ()> {
    static LAUNCHES: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match LAUNCHES.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Held by the tests that launch large routed experts: `large_experts_engaged` and `fast_experts_engaged` count per
/// process, so another such test would add to the counts.
pub fn expert_launch_count() -> std::sync::MutexGuard<'static, ()> {
    static COUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match COUNT.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Held by the tests that run the fast shared-expert tail: `fast_glu_engaged` counts per process, so another such test
/// would add to the count.
pub fn fast_glu_count() -> std::sync::MutexGuard<'static, ()> {
    static COUNT: std::sync::Mutex<()> = std::sync::Mutex::new(());
    match COUNT.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub fn open_cpu() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::with_reported_capacity(1 << 30)
}

pub fn upload<B: Dev>(b: &mut B, bytes: &[u8]) -> B::Allocation {
    let mut a = ok(b.allocate_device_bytes(bytes.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, bytes));
    ok(b.wait());
    a
}

pub fn zeros<B: Dev>(b: &mut B, length: u64) -> B::Allocation {
    upload(b, &vec![0_u8; length as usize])
}

pub fn view<A: DeviceAllocation>(a: &A, length: u64) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, 0, length))
}

pub fn view_at<A: DeviceAllocation>(
    a: &A,
    offset: u64,
    length: u64,
) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, offset, length))
}

pub fn view_mut<A: DeviceAllocation>(a: &mut A, length: u64) -> DeviceAllocationViewMut<'_, A> {
    ok(DeviceAllocationViewMut::new(a, 0, length))
}

pub fn read_f32<B: Dev>(b: &mut B, a: &B::Allocation, count: usize) -> Vec<f32> {
    ok(b.wait());
    let bytes = b.read(a, count as u64 * 4);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// Cached rows as the backends store them under `precision`; under BF16 every
/// value must be exact in BF16, as those of `lcg` are.
pub fn stored(precision: ActivationPrecision, values: &[f32]) -> Vec<u8> {
    match precision {
        ActivationPrecision::F32 => f32_bytes(values),
        ActivationPrecision::Bf16 => bf16_bytes(values),
    }
}

/// `count` cached elements stored under `precision`, widened to F32.
pub fn read_stored<B: Dev>(
    b: &mut B,
    a: &B::Allocation,
    count: usize,
    precision: ActivationPrecision,
) -> Vec<f32> {
    match precision {
        ActivationPrecision::F32 => read_f32(b, a, count),
        ActivationPrecision::Bf16 => {
            ok(b.wait());
            b.read(a, count as u64 * 2)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect()
        }
    }
}

/// Values that are exactly representable in BF16, so F32 and BF16 storage agree.
pub fn lcg(seed: u64, count: usize, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (((state >> 33) as u32 % 2001) as f32 - 1000.) / 1000. * scale;
            f32::from_bits(v.to_bits() & 0xffff_0000)
        })
        .collect()
}

pub struct Diff {
    pub exact: usize,
    pub total: usize,
    pub max_abs: f32,
    pub max_ulp: u64,
}

fn ordered(v: f32) -> i64 {
    let bits = i64::from(v.to_bits() as i32);
    if bits < 0 { i64::MIN - bits } else { bits }
}

pub fn diff(name: &str, gpu: &[f32], cpu: &[f32]) -> Diff {
    assert_eq!(gpu.len(), cpu.len(), "{name}");
    let mut d = Diff {
        exact: 0,
        total: gpu.len(),
        max_abs: 0.0,
        max_ulp: 0,
    };
    for (g, c) in gpu.iter().zip(cpu) {
        assert!(g.is_finite() == c.is_finite(), "{name}: {g} vs {c}");
        if g.to_bits() == c.to_bits() {
            d.exact += 1;
        } else {
            d.max_abs = d.max_abs.max((g - c).abs());
            d.max_ulp = d.max_ulp.max(ordered(*g).abs_diff(ordered(*c)));
        }
    }
    println!(
        "{name}: exact {}/{} max_abs {:e} max_ulp {}",
        d.exact, d.total, d.max_abs, d.max_ulp
    );
    d
}
