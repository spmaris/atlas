//! Grouped attention at every context length where the kernels change, and the
//! digests of the fast kernels, whose bits have no CPU reference: the same
//! inputs print the same lines whatever element the caches are stored in.
//! Compare the `DIGEST` lines of two builds with `--nocapture`.

use super::qwen4_attention_heads::launches;
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, AttentionSums, LinearArithmetic, StoredDType};
use atlas_testkit::ok;

const HEADS: u64 = 16;
const KV: u64 = 2;
const D: u64 = 256;
const ROW: u64 = KV * D;
const OUTPUT: u64 = HEADS * D;
const RATIO: u64 = 4;
/// The most groups a selected token attends.
const BUDGET: u64 = 512;
/// Both sides of every change of kernel, split or batch.
pub(super) const LENGTHS: [u64; 27] = [
    1, 2, 3, 4, 5, 63, 64, 65, 191, 192, 193, 255, 256, 257, 511, 512, 1023, 1024, 2047, 2048,
    2052, 2053, 2304, 2305, 4095, 4096, 4097,
];

/// Bytes of one cached element.
fn width(precision: ActivationPrecision) -> u64 {
    precision.stored_bytes()
}

fn cache_of(precision: ActivationPrecision, values: &[f32]) -> Vec<u8> {
    stored(precision, values)
}

fn read_cache<B: Dev>(
    b: &mut B,
    a: &B::Allocation,
    count: usize,
    precision: ActivationPrecision,
) -> Vec<f32> {
    read_stored(b, a, count, precision)
}

/// The last `tokens` positions of a context of `length`, in one call over
/// caches holding the earlier rows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub length: u64,
    pub tokens: u64,
    pub selected: bool,
    pub precision: ActivationPrecision,
}

impl Case {
    /// Finished groups every token attends; `None` when the first has none.
    fn groups(&self) -> Option<u64> {
        let complete = (self.length - self.tokens + 1) / RATIO;
        (complete != 0).then(|| (complete * 3 / 4).clamp(1, BUDGET))
    }

    pub(super) fn runs(&self) -> bool {
        !self.selected || self.groups().is_some()
    }
}

/// Every output, then both caches widened to F32.
pub(super) fn attend<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    case: Case,
) -> (Vec<f32>, Vec<f32>) {
    attend_in(b, case, upload)
}

/// `attend` with the caches made by `cache`, from their first bytes.
pub(super) fn attend_in<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    case: Case,
    cache: fn(&mut B, &[u8]) -> B::Allocation,
) -> (Vec<f32>, Vec<f32>) {
    let Case {
        length,
        tokens,
        precision,
        ..
    } = case;
    let first = length - tokens;
    let g = ok(GroupedAttentionGeometry::new(
        HEADS,
        KV,
        D,
        64,
        1e-6,
        1e7,
        length,
        precision,
        StoredDType::Bf16,
    ));
    let norm_q = upload(b, &bf16_bytes(&lcg(1, D as usize, 0.5)));
    let norm_k = upload(b, &bf16_bytes(&lcg(2, D as usize, 0.5)));
    let earlier = |seed: u64| {
        let mut cache = lcg(seed, (first * ROW) as usize, 1.0);
        cache.resize((length * ROW) as usize, 0.0);
        cache_of(precision, &cache)
    };
    let cache_bytes = length * ROW * width(precision);
    let mut keys = cache(b, &earlier(7));
    let mut values = cache(b, &earlier(8));
    let mut inputs = Vec::new();
    let mut outs = Vec::new();
    let mut lists = Vec::new();
    for position in first..length {
        let q = lcg(1000 + position, (HEADS * 2 * D) as usize, 3.0);
        let k = lcg(20_000 + position, ROW as usize, 3.0);
        let v = lcg(40_000 + position, ROW as usize, 3.0);
        inputs.push((
            upload(b, &f32_bytes(&q)),
            upload(b, &f32_bytes(&k)),
            upload(b, &f32_bytes(&v)),
        ));
        outs.push(zeros(b, OUTPUT * 4));
        if case.selected {
            let complete = (position + 1) / RATIO;
            let count = case.groups().unwrap_or_default();
            let bytes: Vec<u8> = (0..count)
                .flat_map(|i| ((i * complete / count) as u32).to_le_bytes())
                .collect();
            lists.push(upload(b, &bytes));
        }
    }
    let norms = GroupedAttentionNorms {
        query: view(&norm_q, D * 2),
        key: view(&norm_k, D * 2),
    };
    let count = case.groups().unwrap_or_default();
    let mut selections: Vec<_> = (first..)
        .zip(&lists)
        .map(|(position, list)| GroupedAttentionSelection {
            groups: view(list, count * 4),
            count,
            ratio: RATIO,
            tail_start: (position + 1) / RATIO * RATIO,
        })
        .collect();
    let mut rows: Vec<_> = inputs
        .iter()
        .zip(&mut outs)
        .map(|((q, k, v), out)| GroupedAttentionSequenceRow {
            inputs: GroupedAttentionInputs {
                gated_query: view(q, OUTPUT * 2 * 4),
                key: view(k, ROW * 4),
                value: view(v, ROW * 4),
            },
            output: view_mut(out, OUTPUT * 4),
        })
        .collect();
    let cache = GroupedAttentionCache {
        keys: view_mut(&mut keys, cache_bytes),
        values: view_mut(&mut values, cache_bytes),
    };
    match (tokens, case.selected) {
        (1, false) => {
            let Some(row) = rows.pop() else {
                unreachable!("one token")
            };
            ok(b.execute_grouped_attention(row.inputs, norms, g, first, cache, row.output));
        }
        (1, true) => {
            let (Some(row), Some(selection)) = (rows.pop(), selections.pop()) else {
                unreachable!("one token and its groups")
            };
            ok(b.execute_grouped_attention_selected(
                row.inputs, norms, g, first, selection, cache, row.output,
            ));
        }
        (_, false) => ok(b.execute_grouped_attention_sequence(&norms, g, first, &mut rows, cache)),
        (_, true) => ok(b.execute_grouped_attention_selected_sequence(
            &norms,
            g,
            first,
            &mut rows,
            &selections,
            cache,
        )),
    }
    drop(rows);
    let mut output = Vec::new();
    for out in &outs {
        output.extend(read_f32(b, out, OUTPUT as usize));
    }
    let cached = (length * ROW) as usize;
    let mut caches = read_cache(b, &keys, cached, precision);
    caches.extend(read_cache(b, &values, cached, precision));
    (output, caches)
}

/// FNV-1a over the bits.
fn digest(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

fn print(kernels: &str, case: Case, (output, caches): (Vec<f32>, Vec<f32>)) {
    let name = format!(
        "{kernels}/l{}/n{}/{}",
        case.length,
        case.tokens,
        if case.selected { "selected" } else { "dense" }
    );
    println!("DIGEST {name} {:016x}", digest(&output));
    println!("DIGEST {name}/cache {:016x}", digest(&caches));
}

fn case(length: u64, tokens: u64, selected: bool) -> Case {
    Case {
        length,
        tokens: tokens.min(length),
        selected,
        precision: ActivationPrecision::Bf16,
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_decode_digests_over_every_boundary() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_attention_sums(AttentionSums::Split);
    for length in LENGTHS {
        for tokens in [1, 5] {
            for selected in [false, true] {
                let case = case(length, tokens, selected);
                if !case.runs() || (tokens > 1 && case.tokens == 1) {
                    continue;
                }
                let (result, split) = launches("split_attention", || attend(&mut gpu, case));
                if !selected && case.length - case.tokens >= 191 {
                    assert!(split > 0, "{case:?}: the split kernel did not run");
                }
                print("split", case, result);
            }
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_prompt_digests_over_every_boundary() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    // The last one takes more than one pass over the scratch.
    let cases = LENGTHS.map(|l| (l, 20)).into_iter().chain([(1024, 530)]);
    for (length, tokens) in cases {
        for selected in [false, true] {
            let case = case(length, tokens, selected);
            if !case.runs() {
                continue;
            }
            let before = gpu.fast_attention_engaged();
            let result = attend(&mut gpu, case);
            assert_eq!(gpu.fast_attention_engaged(), before + 1, "{case:?}");
            print("fast", case, result);
        }
    }
}
