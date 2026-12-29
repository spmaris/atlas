//! The 2-byte caches of BF16 activations: the exact kernels against the
//! reference at every boundary, and the fault a value raises that a 2-byte row
//! cannot hold.

use super::qwen4_stored_digest::{Case, LENGTHS, attend};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, AttentionSums, LinearArithmetic, StoredDType};
use atlas_testkit::ok;

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_stored_attention_matches_the_reference_over_every_boundary() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for length in LENGTHS {
        for tokens in [1, 5] {
            for selected in [false, true] {
                for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                    let case = Case {
                        length,
                        tokens: tokens.min(length),
                        selected,
                        precision,
                    };
                    if !case.runs() {
                        continue;
                    }
                    let (output, caches) = attend(&mut gpu, case);
                    let (expected, expected_caches) = attend(&mut cpu, case);
                    assert!(bits(&output) == bits(&expected), "{case:?}: output");
                    assert!(bits(&caches) == bits(&expected_caches), "{case:?}: caches");
                }
            }
        }
    }
}

const HEADS: u64 = 16;
const KV: u64 = 2;
const D: u64 = 256;
const ROW: u64 = KV * D;
/// Long enough for the split kernels.
const FIRST: u64 = 200;
const TOKENS: u64 = 3;
const CONTEXT: u64 = FIRST + TOKENS;

/// Three tokens through the entry `call`; with `low_bit` one value element of
/// the second (the only one of a one-token call) has a bit below BF16. Returns
/// the outputs once the device has completed.
fn outputs(
    gpu: &mut RocmDeviceMemory,
    call: &str,
    precision: ActivationPrecision,
    low_bit: bool,
) -> Result<Vec<u8>, BackendError> {
    gpu.set_linear_arithmetic(match call {
        "fast" => LinearArithmetic::Fast,
        _ => LinearArithmetic::Precise,
    });
    gpu.set_attention_sums(match call {
        "split" | "split sequence" => AttentionSums::Split,
        _ => AttentionSums::Ordered,
    });
    let used = match call {
        "one" | "split" => 1,
        _ => TOKENS,
    };
    let g = ok(GroupedAttentionGeometry::new(
        HEADS,
        KV,
        D,
        64,
        1e-6,
        1e7,
        CONTEXT,
        precision,
        StoredDType::Bf16,
    ));
    let norm = upload(gpu, &bf16_bytes(&lcg(1, D as usize, 0.5)));
    let norms = GroupedAttentionNorms {
        query: view(&norm, D * 2),
        key: view(&norm, D * 2),
    };
    let inputs: Vec<_> = (0..used)
        .map(|r| {
            let q = lcg(10 + r, (HEADS * 2 * D) as usize, 3.0);
            let k = lcg(20 + r, ROW as usize, 3.0);
            let mut v = lcg(30 + r, ROW as usize, 3.0);
            if low_bit && r == 1.min(used - 1) {
                // The last element of the second kv head.
                let at = (ROW - 1) as usize;
                v[at] = f32::from_bits(v[at].to_bits() | 1);
            }
            [q, k, v].map(|x| upload(gpu, &f32_bytes(&x)))
        })
        .collect();
    let cache_bytes = CONTEXT * ROW * precision.stored_bytes();
    let mut caches: Vec<_> = (0..used)
        .map(|_| [zeros(gpu, cache_bytes), zeros(gpu, cache_bytes)])
        .collect();
    let mut outs: Vec<_> = (0..used).map(|_| zeros(gpu, HEADS * D * 4)).collect();
    let inputs_of = |r: usize| GroupedAttentionInputs {
        gated_query: view(&inputs[r][0], HEADS * 2 * D * 4),
        key: view(&inputs[r][1], ROW * 4),
        value: view(&inputs[r][2], ROW * 4),
    };
    let engaged = gpu.fast_attention_engaged();
    match call {
        "rows" => {
            let mut rows: Vec<_> = caches
                .iter_mut()
                .zip(&mut outs)
                .enumerate()
                .map(|(r, ([keys, values], out))| GroupedAttentionRow {
                    inputs: inputs_of(r),
                    position: FIRST,
                    cache: GroupedAttentionCache {
                        keys: view_mut(keys, cache_bytes),
                        values: view_mut(values, cache_bytes),
                    },
                    output: view_mut(out, HEADS * D * 4),
                })
                .collect();
            ok(gpu.execute_grouped_attention_rows(&norms, g, &mut rows));
        }
        "one" | "split" => {
            let [keys, values] = &mut caches[0];
            let cache = GroupedAttentionCache {
                keys: view_mut(keys, cache_bytes),
                values: view_mut(values, cache_bytes),
            };
            ok(gpu.execute_grouped_attention(
                inputs_of(0),
                norms,
                g,
                FIRST,
                cache,
                view_mut(&mut outs[0], HEADS * D * 4),
            ));
        }
        _ => {
            let [keys, values] = &mut caches[0];
            let cache = GroupedAttentionCache {
                keys: view_mut(keys, cache_bytes),
                values: view_mut(values, cache_bytes),
            };
            let mut rows: Vec<_> = outs
                .iter_mut()
                .enumerate()
                .map(|(r, out)| GroupedAttentionSequenceRow {
                    inputs: inputs_of(r),
                    output: view_mut(out, HEADS * D * 4),
                })
                .collect();
            ok(gpu.execute_grouped_attention_sequence(&norms, g, FIRST, &mut rows, cache));
        }
    }
    assert_eq!(
        gpu.fast_attention_engaged() - engaged,
        u64::from(call == "fast"),
        "{call}"
    );
    match gpu.wait() {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let read: Result<Vec<_>, _> = outs
        .iter()
        .map(|out| gpu.read_allocation_bytes(out, 0, HEADS * D * 4))
        .collect();
    read.map(|outputs| outputs.concat())
}

/// Raises device faults, which whichever call completes next reports: each entry
/// runs in a process of its own, so that no other test can receive them.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_a_value_below_bf16_fails_the_next_completion() {
    const CHILD: &str = "ATLAS_ROCM_STORED_FAULT_CHILD";
    let Ok(call) = std::env::var(CHILD) else {
        let name = "qwen4_stored::rocm_a_value_below_bf16_fails_the_next_completion";
        for call in ["one", "rows", "sequence", "fast", "split", "split sequence"] {
            let status = ok(std::process::Command::new(ok(std::env::current_exe()))
                .args(["--exact", name, "--ignored"])
                .env(CHILD, call)
                .status());
            assert!(status.success(), "the child process failed: {call}");
        }
        return;
    };
    let mut gpu = open_gpu();
    let bf16 = ActivationPrecision::Bf16;
    let clean = ok(outputs(&mut gpu, &call, bf16, false));
    let message = match outputs(&mut gpu, &call, bf16, true) {
        Ok(_) => String::from("no error"),
        Err(e) => e.to_string(),
    };
    assert!(message.contains("AtlasFlowFault"), "{call}: {message}");
    let again = ok(outputs(&mut gpu, &call, bf16, false));
    assert!(again == clean, "{call}: after the fault");
    // A 4-byte row holds the value as it is.
    ok(outputs(&mut gpu, &call, ActivationPrecision::F32, true));
}
