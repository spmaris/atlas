use atlas_testkit::backend::hyper_connection as support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use support::*;

/// Documented tolerance: the repository's `1e-5 * (1 + |reference|)` convention.
/// Only `expf` (sigmoid, softmax) may differ in the last bits; every other
/// operation is bit-identical by construction.
fn within_tolerance(actual: f32, reference: f32) -> bool {
    (actual - reference).abs() <= 1e-5 * (1.0 + reference.abs())
}

#[derive(Default)]
struct Stats {
    max_ulp: u64,
    max_abs: f32,
    max_rel: f32,
    exact: usize,
    total: usize,
}

impl Stats {
    fn record(&mut self, name: &str, actual: &[f32], reference: &[f32]) {
        assert_eq!(actual.len(), reference.len(), "{name}");
        for (index, (a, e)) in actual.iter().zip(reference).enumerate() {
            assert!(
                within_tolerance(*a, *e),
                "{name}[{index}]: gpu {a} vs cpu {e}"
            );
            let abs = (a - e).abs();
            self.max_abs = self.max_abs.max(abs);
            self.max_rel = self.max_rel.max(abs / e.abs().max(f32::MIN_POSITIVE));
            self.max_ulp = self.max_ulp.max(ulp_distance(*a, *e));
            self.total += 1;
            if a.to_bits() == e.to_bits() {
                self.exact += 1;
            }
        }
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_hyper_connection_matches_cpu_within_the_documented_tolerance() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    let mut fixtures = all_fixtures();
    fixtures.push(random_fixture("s4_d1024_real_like", 4, 1024, 20));
    let mut stats = Stats::default();
    let mut bytes = 0_u64;
    for f in &fixtures {
        let g = f.geometry();
        bytes += g.stream_bytes() + g.weight_bytes() + g.base_bytes() + g.coefficient_bytes();
        let (cy, cc) = evaluate_pre(&mut cpu, f);
        let (gy, gc) = evaluate_pre(&mut gpu, f);
        stats.record(&format!("{} pre y", f.name), &gy, &cy);
        stats.record(&format!("{} pre coefficients", f.name), &gc, &cc);
        // Post on identical inputs isolates the post kernel, which has no
        // transcendental: it must be bit-identical.
        let cpu_post = evaluate_post(&mut cpu, f, &cc);
        let gpu_post = evaluate_post(&mut gpu, f, &cc);
        same_bits(&gpu_post, &cpu_post, &format!("{} post", f.name));
        stats.record(&format!("{} post", f.name), &gpu_post, &cpu_post);
        let cpu_head = evaluate_head(&mut cpu, f);
        let gpu_head = evaluate_head(&mut gpu, f);
        stats.record(&format!("{} head", f.name), &gpu_head, &cpu_head);
        println!(
            "fixture {}: pre y exact={} head exact={}",
            f.name,
            gy.iter().zip(&cy).all(|(a, b)| a.to_bits() == b.to_bits()),
            gpu_head
                .iter()
                .zip(&cpu_head)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    println!(
        "rocm hyper-connection: values={} bit_identical={} max_ulp={} max_abs={:e} max_rel={:e} bytes={}",
        stats.total, stats.exact, stats.max_ulp, stats.max_abs, stats.max_rel, bytes
    );
}

/// Mixing dots longer than one round of the device's partial buffer (256 blocks of 128 elements),
/// ragged last block, and a stream count that gives more mixing rows than one thread block. Post has no
/// transcendental and must be bit-identical; the `expf` outputs must agree with the CPU in almost
/// every bit (a changed dot order would flip far more than the rare `expf` last-bit cases).
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_hyper_connection_dots_beyond_one_round_of_partials_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    let mut stats = Stats::default();
    for (name, streams, hidden, iterations) in [
        ("s4_d8200_257_blocks", 4_usize, 8200_usize, 20_u32),
        ("s4_d4096_real", 4, 4096, 20),
        ("s3_d11000_258_blocks", 3, 11_000, 2),
        ("s17_d130_many_mixes", 17, 130, 3),
    ] {
        let f = random_fixture(name, streams, hidden, iterations);
        let (cy, cc) = evaluate_pre(&mut cpu, &f);
        let (gy, gc) = evaluate_pre(&mut gpu, &f);
        stats.record(&format!("{name} pre y"), &gy, &cy);
        stats.record(&format!("{name} pre coefficients"), &gc, &cc);
        let cpu_post = evaluate_post(&mut cpu, &f, &cc);
        let gpu_post = evaluate_post(&mut gpu, &f, &cc);
        same_bits(&gpu_post, &cpu_post, &format!("{name} post"));
        stats.record(&format!("{name} post"), &gpu_post, &cpu_post);
        let cpu_head = evaluate_head(&mut cpu, &f);
        let gpu_head = evaluate_head(&mut gpu, &f);
        stats.record(&format!("{name} head"), &gpu_head, &cpu_head);
    }
    println!(
        "rocm hyper-connection long dots: values={} bit_identical={} max_ulp={}",
        stats.total, stats.exact, stats.max_ulp
    );
    assert!(
        stats.exact * 100 >= stats.total * 97,
        "{} of {} values exact",
        stats.exact,
        stats.total
    );
}
