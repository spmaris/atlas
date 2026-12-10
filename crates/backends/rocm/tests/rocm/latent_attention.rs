//! ROCm parity for the latent-sink attention primitives against the CPU
//! reference. The weightless RMS has no transcendental and must be bit
//! identical; the rotary at position 0 (`cos 0 = 1`, `sin 0 = 0` exactly) must
//! be bit identical including signed zeros; everything else is held to the
//! repository tolerance `1e-5 * (1 + |reference|)`, where only `expf`, `sinf`
//! and `cosf` can differ from the CPU in the last bits.
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::backend::latent_attention::*;

fn within_tolerance(actual: f32, reference: f32) -> bool {
    (actual - reference).abs() <= 1e-5 * (1.0 + reference.abs())
}

#[derive(Default)]
struct Stats {
    values: usize,
    exact: usize,
    max_ulp: u64,
    max_abs: f32,
    max_rel: f32,
}

impl Stats {
    fn record(&mut self, name: &str, gpu: &[f32], cpu: &[f32]) {
        assert_eq!(gpu.len(), cpu.len(), "{name}");
        for (index, (a, e)) in gpu.iter().zip(cpu).enumerate() {
            assert!(
                within_tolerance(*a, *e),
                "{name}[{index}]: gpu {a} vs cpu {e}"
            );
            let abs = (a - e).abs();
            self.max_abs = self.max_abs.max(abs);
            self.max_rel = self.max_rel.max(abs / e.abs().max(f32::MIN_POSITIVE));
            self.max_ulp = self.max_ulp.max(ulp_distance(*a, *e));
            self.values += 1;
            if a.to_bits() == e.to_bits() {
                self.exact += 1;
            }
        }
    }

    fn report(&self, label: &str) {
        println!(
            "rocm {label}: values={} bit_identical={} max_ulp={} max_abs={:e} max_rel={:e}",
            self.values, self.exact, self.max_ulp, self.max_abs, self.max_rel
        );
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_latent_attention_primitives_match_cpu_within_the_documented_tolerance() {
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

    let mut rms = Stats::default();
    for (rows, features) in [(1, 7), (2, 128), (3, 129), (64, 512), (1, 1024), (1, 4096)] {
        let x = values((rows * 7 + features) as u64, rows * features, 3.0);
        let g = run_rms(&mut gpu, &x, rows as u64, features as u64, 1e-6);
        let c = run_rms(&mut cpu, &x, rows as u64, features as u64, 1e-6);
        same_bits(&g, &c, &format!("rms {rows}x{features}"));
        rms.record("rms", &g, &c);
    }
    // Heavy-tailed rows make the square root land on many different values;
    // a native (not correctly rounded) v_sqrt_f32 shows up here in release.
    for (seed, amplitude) in [(1_u64, 3.0_f32), (2, 40.0), (3, 0.01), (4, 1000.0)] {
        let mut x = values(seed, 64 * 512, amplitude);
        for v in x.iter_mut() {
            *v = *v * *v * *v / amplitude;
        }
        let g = run_rms(&mut gpu, &x, 64, 512, 1e-6);
        let c = run_rms(&mut cpu, &x, 64, 512, 1e-6);
        same_bits(&g, &c, &format!("rms heavy-tailed amplitude {amplitude}"));
        rms.record("rms heavy-tailed", &g, &c);
    }
    rms.report("unweighted_rms");

    let yarn = ok(YarnParameters::new(16., 65_536, 32., 1.));
    let mut rotary = Stats::default();
    for (rows, width, dims) in [
        (1_u64, 4_u64, 4_u64),
        (8, 16, 6),
        (1, 512, 64),
        (64, 512, 64),
    ] {
        for position in [0_u64, 1, 7, 1000] {
            for inverse in [false, true] {
                let x = values(rows * width + position, (rows * width) as usize, 2.0);
                let g = run_rotary(
                    &mut gpu,
                    &x,
                    rows,
                    width,
                    dims,
                    160_000.,
                    Some(yarn),
                    position,
                    inverse,
                );
                let c = run_rotary(
                    &mut cpu,
                    &x,
                    rows,
                    width,
                    dims,
                    160_000.,
                    Some(yarn),
                    position,
                    inverse,
                );
                if position == 0 {
                    same_bits(&g, &c, &format!("rotary pos 0 {rows}x{width}"));
                }
                rotary.record(&format!("rotary pos {position}"), &g, &c);
            }
        }
    }
    let zeros = [7.5, -3.25, 0.0, -0.0, -0.0, 0.0];
    for inverse in [false, true] {
        let g = run_rotary(&mut gpu, &zeros, 1, 6, 4, 10_000., None, 0, inverse);
        let c = run_rotary(&mut cpu, &zeros, 1, 6, 4, 10_000., None, 0, inverse);
        same_bits(&g, &c, "signed zeros");
    }
    rotary.report("tail_rotary");

    let mut sink = Stats::default();
    let mut fixtures = sink_fixtures();
    fixtures.push(sink_fixture("h64_d512_k1_real_like", 64, 512, 1));
    fixtures.push(sink_fixture("h4_d512_k4", 4, 512, 4));
    for f in &fixtures {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            let g = run_sink(
                &mut gpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                f.heads as u64,
                f.head_dim as u64,
                dtype,
            );
            let c = run_sink(
                &mut cpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                f.heads as u64,
                f.head_dim as u64,
                dtype,
            );
            sink.record(&format!("sink {} {dtype:?}", f.name), &g, &c);
        }
    }
    let nan = run_sink(
        &mut gpu,
        &[f32::NAN, 0., 0., 0.],
        &[1.; 4],
        &[0.],
        1,
        4,
        StoredDType::F32,
    );
    assert!(nan.iter().all(|v| v.is_nan()));
    sink.report("sink_attention");
}

/// Blocked dots longer than one round of the device's partial buffer (256 blocks of 128 elements)
/// with a ragged last block: the block order and the ascending partial sum must still match the CPU
/// reference bit for bit (the weightless RMS). The sink probabilities go through `expf`, so the sink
/// is held to the repository tolerance only; its long-dot code path is the same block dot.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_blocked_dots_beyond_one_round_of_partials_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    for (rows, features) in [(3_u64, 32_900_u64), (2, 65_541), (2, 32_768), (70, 130)] {
        let x = values(rows * 31 + features, (rows * features) as usize, 3.0);
        let g = run_rms(&mut gpu, &x, rows, features, 1e-6);
        let c = run_rms(&mut cpu, &x, rows, features, 1e-6);
        same_bits(&g, &c, &format!("long rms {rows}x{features}"));
    }
    let mut sink = Stats::default();
    for (name, heads, head_dim, keys) in [
        ("h3_d33000_k3", 3_usize, 33_000_usize, 3_usize),
        ("h5_d300_k4", 5, 300, 4),
        ("h70_d130_k2", 70, 130, 2),
    ] {
        let f = sink_fixture(name, heads, head_dim, keys);
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            let g = run_sink(
                &mut gpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                heads as u64,
                head_dim as u64,
                dtype,
            );
            let c = run_sink(
                &mut cpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                heads as u64,
                head_dim as u64,
                dtype,
            );
            sink.record(&format!("sink {name} {dtype:?}"), &g, &c);
        }
    }
    sink.report("long sink_attention");
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_sink_attention_across_key_tiles_matches_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    let mut sink = Stats::default();
    for (name, heads, head_dim, keys) in [
        ("h64_d512_k130", 64_usize, 512_usize, 130_usize),
        ("h4_d512_k256", 4, 512, 256),
        ("h4_d512_k257", 4, 512, 257),
        ("h3_d300_k700", 3, 300, 700),
    ] {
        let f = sink_fixture(name, heads, head_dim, keys);
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            let g = run_sink(
                &mut gpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                heads as u64,
                head_dim as u64,
                dtype,
            );
            let c = run_sink(
                &mut cpu,
                &f.q,
                &f.key_rows,
                &f.sinks,
                heads as u64,
                head_dim as u64,
                dtype,
            );
            sink.record(&format!("sink {name} {dtype:?}"), &g, &c);
        }
    }
    sink.report("tiled sink_attention");
}
