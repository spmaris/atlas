//! The gated Engram add on the device against the CPU reference.

use atlas_backend::*;
use atlas_core::StoredDType;

use super::qwen4_support::*;
use atlas_testkit::ok;

struct Case {
    streams: usize,
    hidden: usize,
    dtype: StoredDType,
    /// The product of the weights in one matrix, as GGUF files store it.
    folded: bool,
    amplitude: f32,
}

fn run<B: Dev + NgramEmbeddingExecutionBackend>(b: &mut B, case: &Case) -> Vec<f32> {
    let flat = case.streams * case.hidden;
    let g = ok(EngramGateGeometry::new(
        case.streams as u64,
        case.hidden as u64,
        1e-20,
        case.dtype,
    ));
    let weights = |seed| {
        let values = lcg(seed, flat, 1.5);
        match case.dtype {
            StoredDType::Bf16 => bf16_bytes(&values),
            _ => f32_bytes(&values),
        }
    };
    let streams = upload(b, &f32_bytes(&lcg(1, flat, case.amplitude)));
    let projected = upload(b, &f32_bytes(&lcg(2, flat + case.hidden, 0.7)));
    let (query, key) = (upload(b, &weights(3)), upload(b, &weights(4)));
    let mut output = zeros(b, g.stream_bytes());
    ok(b.execute_engram_gate(
        EngramGateInputs {
            streams: view(&streams, g.stream_bytes()),
            projected: view(&projected, g.projected_bytes()),
            query_weight: view(&query, g.weight_bytes()),
            key_weight: (!case.folded).then(|| view(&key, g.weight_bytes())),
        },
        g,
        view_mut(&mut output, g.stream_bytes()),
    ));
    read_f32(b, &output, flat)
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_engram_gate_matches_the_cpu_reference() {
    let (mut gpu, mut cpu) = (open_gpu(), open_cpu());
    let (mut exact, mut total) = (0, 0);
    // The released shape, a width below one summation block, a ragged one, and
    // one with more blocks than a round of partials holds.
    for (streams, hidden) in [(4, 5120), (2, 32), (3, 1000), (1, 33_000)] {
        for (dtype, folded) in [
            (StoredDType::Bf16, false),
            (StoredDType::F32, false),
            (StoredDType::F32, true),
        ] {
            for amplitude in [2.0, 0.0] {
                let case = Case {
                    streams,
                    hidden,
                    dtype,
                    folded,
                    amplitude,
                };
                let name =
                    format!("{streams}x{hidden} {dtype:?} folded={folded} amplitude {amplitude}");
                let found = diff(&name, &run(&mut gpu, &case), &run(&mut cpu, &case));
                // Only the gate's exponential may round differently.
                assert!(found.max_ulp <= 4 || found.max_abs <= 1e-6, "{name}");
                exact += found.exact;
                total += found.total;
            }
        }
    }
    assert!(exact * 100 >= total * 97, "{exact} of {total} values exact");
}
