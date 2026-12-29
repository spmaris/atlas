//! Fast attention whose sums are split over parts of the context: against the formula in
//! double precision, and bit for bit between every entry a token can come through.

use super::qwen4_attention_heads::{Case, SHARED, attend, launches};
use super::qwen4_attention_seq::same_bits;
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{RocmAllocation, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, AttentionSums, StoredDType};
use atlas_testkit::ok;

const FORMATS: (StoredDType, ActivationPrecision) = (StoredDType::Bf16, ActivationPrecision::Bf16);
const D: usize = 256;
const HEADS: usize = 16;
const KV: usize = 2;
const RATIO: u64 = 4;
/// Tokens attending fewer keys stay on the exact kernels.
const FIRST_SPLIT: usize = 192;
/// Floats before and after each output that a launch must leave alone.
const GUARD: usize = 64;
const SENTINEL: f32 = -12345.0;
/// Key counts on both sides of every change of kernel or split.
const LENGTHS: [u64; 12] = [
    191, 192, 193, 511, 512, 1023, 1024, 2048, 2052, 2053, 4100, 16384,
];

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1) & 0xffff_0000)
}

/// One token: its position, the earlier groups it attends (`None` = all positions).
#[derive(Clone)]
struct Token {
    position: u64,
    groups: Option<Vec<u32>>,
}

impl Token {
    fn dense(length: u64) -> Self {
        Self {
            position: length - 1,
            groups: None,
        }
    }

    fn tail_start(&self) -> u64 {
        (self.position + 1) / RATIO * RATIO
    }

    /// The attended positions in order.
    fn attended(&self) -> Vec<u64> {
        match &self.groups {
            None => (0..=self.position).collect(),
            Some(groups) => groups
                .iter()
                .flat_map(|&g| (0..RATIO).map(move |i| u64::from(g) * RATIO + i))
                .chain(self.tail_start()..=self.position)
                .collect(),
        }
    }
}

/// Host copies of one token's inputs and cache, all functions of its position.
struct Host {
    gated: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

fn host(t: &Token) -> Host {
    let rows = t.position as usize * KV * D;
    let cache = |seed| {
        let mut c = lcg(seed, rows, 1.0);
        c.resize(rows + 2 * KV * D, 0.0);
        c
    };
    Host {
        gated: lcg(100 + t.position, HEADS * 2 * D, 3.0),
        key: lcg(200 + t.position, KV * D, 3.0),
        value: lcg(300 + t.position, KV * D, 3.0),
        keys: cache(7),
        values: cache(8),
    }
}

/// Root of the mean squared relative error of `got` against the formula in `f64`, all keys in one sum.
fn error(t: &Token, x: &Host, got: &[f32]) -> f64 {
    let weights = |seed| -> Vec<f64> {
        lcg(seed, D, 0.5)
            .into_iter()
            .map(|w| 1.0 + f64::from(bf16(w)))
            .collect()
    };
    let (query_norm, key_norm) = (weights(1), weights(2));
    let rotated = |x: &[f32], norm: &[f64]| -> Vec<f64> {
        let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / D as f64;
        let y: Vec<f64> = x
            .iter()
            .zip(norm)
            .map(|(&v, w)| f64::from(v) / (mean + 1e-6).sqrt() * w)
            .collect();
        let mut z = y.clone();
        for i in 0..32 {
            let exponent = (2 * i) as f32 / 64.0;
            let frequency = 1.0 / 1e7_f64.powf(f64::from(exponent)) as f32;
            let angle = f64::from(t.position as f32 * frequency);
            let (c, s) = (
                f64::from(bf16(angle.cos() as f32)),
                f64::from(bf16(angle.sin() as f32)),
            );
            z[i] = y[i] * c - y[i + 32] * s;
            z[i + 32] = y[i + 32] * c + y[i] * s;
        }
        z
    };
    let attended = t.attended();
    let (mut wrong, mut size) = (0.0, 0.0);
    for head in 0..HEADS {
        let kh = head / (HEADS / KV);
        let q = rotated(&x.gated[head * 2 * D..][..D], &query_norm);
        let own = rotated(&x.key[kh * D..][..D], &key_norm);
        let scores: Vec<f64> = attended
            .iter()
            .map(|&p| {
                let row = &x.keys[(p as usize * KV + kh) * D..][..D];
                let dot: f64 = if p == t.position {
                    q.iter().zip(&own).map(|(a, b)| a * b).sum()
                } else {
                    q.iter().zip(row).map(|(a, &b)| a * f64::from(b)).sum()
                };
                dot / 16.0
            })
            .collect();
        let most = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let shares: Vec<f64> = scores.iter().map(|s| (s - most).exp()).collect();
        let total: f64 = shares.iter().sum();
        for j in 0..D {
            let sum: f64 = attended
                .iter()
                .zip(&shares)
                .map(|(&p, w)| {
                    let v = if p == t.position {
                        x.value[kh * D + j]
                    } else {
                        x.values[(p as usize * KV + kh) * D + j]
                    };
                    w * f64::from(v)
                })
                .sum();
            let gate = 1.0 / (1.0 + (-f64::from(x.gated[(head * 2 + 1) * D + j])).exp());
            let want = sum / total * gate;
            wrong += (f64::from(got[head * D + j]) - want).powi(2);
            size += want * want;
        }
    }
    (wrong / size).sqrt()
}

/// Device copies of the tokens, each with caches of its own.
struct Device {
    inputs: Vec<[RocmAllocation; 3]>,
    caches: Vec<[RocmAllocation; 2]>,
    outs: Vec<RocmAllocation>,
}

/// `rows`: the cache rows each token gets at least, zeros past its own.
fn device(b: &mut RocmDeviceMemory, hosts: &[Host], rows: usize) -> Device {
    let guarded = f32_bytes(&vec![SENTINEL; HEADS * D + 2 * GUARD]);
    Device {
        inputs: hosts
            .iter()
            .map(|x| [&x.gated, &x.key, &x.value].map(|v| upload(b, &f32_bytes(v))))
            .collect(),
        caches: hosts
            .iter()
            .map(|x| {
                [&x.keys, &x.values].map(|v| {
                    let mut cache = v.clone();
                    cache.resize(v.len().max(rows * KV * D), 0.0);
                    upload(b, &stored(FORMATS.1, &cache))
                })
            })
            .collect(),
        outs: hosts.iter().map(|_| upload(b, &guarded)).collect(),
    }
}

/// Runs the tokens in one rows call (`together`, unlimited only) or one call each. Returns each
/// token's output, keys and values, after checking the guards around the output.
fn run(
    b: &mut RocmDeviceMemory,
    tokens: &[Token],
    hosts: &[Host],
    together: bool,
) -> Vec<[Vec<f32>; 3]> {
    // Rows of one call share a geometry, and with it the size of their caches.
    let longest = tokens.iter().map(|t| t.position + 2).max().unwrap_or(1);
    let mut d = device(b, hosts, if together { longest as usize } else { 0 });
    let norm_q = upload(b, &bf16_bytes(&lcg(1, D, 0.5)));
    let norm_k = upload(b, &bf16_bytes(&lcg(2, D, 0.5)));
    let norms = GroupedAttentionNorms {
        query: view(&norm_q, D as u64 * 2),
        key: view(&norm_k, D as u64 * 2),
    };
    let row_bytes = (KV * D * 4) as u64;
    let cached_row = (KV * D) as u64 * FORMATS.1.stored_bytes();
    let out_bytes = (HEADS * D * 4) as u64;
    let geometry = |max_context| {
        ok(GroupedAttentionGeometry::new(
            HEADS as u64,
            KV as u64,
            D as u64,
            64,
            1e-6,
            1e7,
            max_context,
            FORMATS.1,
            FORMATS.0,
        ))
    };
    let mut rows = Vec::new();
    for (((t, x), cache), out) in tokens
        .iter()
        .zip(&d.inputs)
        .zip(&mut d.caches)
        .zip(&mut d.outs)
    {
        let bytes = cached_row
            * match together {
                true => longest,
                false => t.position + 2,
            };
        let [keys, values] = cache;
        rows.push(GroupedAttentionRow {
            inputs: GroupedAttentionInputs {
                gated_query: view(&x[0], out_bytes * 2),
                key: view(&x[1], row_bytes),
                value: view(&x[2], row_bytes),
            },
            position: t.position,
            cache: GroupedAttentionCache {
                keys: view_mut(keys, bytes),
                values: view_mut(values, bytes),
            },
            output: ok(DeviceAllocationViewMut::new(
                out,
                GUARD as u64 * 4,
                out_bytes,
            )),
        });
    }
    if together {
        ok(b.execute_grouped_attention_rows(&norms, geometry(longest), &mut rows));
    } else {
        for (t, row) in tokens.iter().zip(rows) {
            let g = geometry(t.position + 2);
            match &t.groups {
                None => ok(b.execute_grouped_attention(
                    row.inputs,
                    norms.reborrow(),
                    g,
                    t.position,
                    row.cache,
                    row.output,
                )),
                Some(groups) => {
                    let bytes: Vec<u8> = groups.iter().flat_map(|g| g.to_le_bytes()).collect();
                    let list = upload(b, &bytes);
                    let selection = GroupedAttentionSelection {
                        groups: view(&list, bytes.len() as u64),
                        count: groups.len() as u64,
                        ratio: RATIO,
                        tail_start: t.tail_start(),
                    };
                    ok(b.execute_grouped_attention_selected(
                        row.inputs,
                        norms.reborrow(),
                        g,
                        t.position,
                        selection,
                        row.cache,
                        row.output,
                    ));
                }
            }
        }
    }
    let mut results = Vec::new();
    for ((x, [keys, values]), out) in hosts.iter().zip(&d.caches).zip(&d.outs) {
        let all = read_f32(b, out, HEADS * D + 2 * GUARD);
        let (before, rest) = all.split_at(GUARD);
        let (output, after) = rest.split_at(HEADS * D);
        assert!(
            before.iter().chain(after).all(|v| *v == SENTINEL),
            "output guard"
        );
        results.push([
            output.to_vec(),
            read_stored(b, keys, x.keys.len(), FORMATS.1),
            read_stored(b, values, x.values.len(), FORMATS.1),
        ]);
    }
    results
}

/// The limited token at `position` attending `count` groups spread over the context. `own` says
/// whether a group the token itself completes is among them.
fn limited(position: u64, count: u32, own: bool) -> Token {
    let complete = ((position + 1) / RATIO) as u32;
    let usable = if own { complete } else { complete - 1 };
    let groups = (0..count)
        .map(|i| usable - 1 - (count - 1 - i) * (usable - 1) / count)
        .collect();
    Token {
        position,
        groups: Some(groups),
    }
}

fn limited_tokens() -> Vec<Token> {
    let mut tokens = Vec::new();
    for tail in 0..RATIO {
        // 2048 keys and a tail of 0 to 3.
        tokens.push(limited(2111 + tail, 512, true));
        for count in [48, 128, 256] {
            tokens.push(limited(2111 + tail, count, true));
        }
    }
    // The token completes a group that was not selected, so its own key is not attended.
    tokens.push(limited(2111, 512, false));
    tokens.push(limited(2111, 48, false));
    // 191 and 192 keys.
    tokens.push(limited(2114, 47, true));
    tokens.push(limited(2111, 48, true));
    tokens
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_matches_the_formula_and_writes_the_exact_cache() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let dense = LENGTHS.map(Token::dense);
    for t in dense.into_iter().chain(limited_tokens()) {
        let tag = format!(
            "position {} groups {:?}",
            t.position,
            t.groups.as_ref().map(Vec::len)
        );
        let hosts = [host(&t)];
        let tokens = [t];
        gpu.set_attention_sums(AttentionSums::Ordered);
        let exact = run(&mut gpu, &tokens, &hosts, false);
        gpu.set_attention_sums(AttentionSums::Split);
        let fast = run(&mut gpu, &tokens, &hosts, false);
        for (exact, fast) in exact.iter().zip(&fast) {
            if tokens[0].attended().len() < FIRST_SPLIT {
                same_bits(&format!("{tag} output"), &exact[0], &fast[0]);
            } else {
                assert!(exact[0] != fast[0], "{tag}: the split kernel did not run");
                let (a, b) = (
                    error(&tokens[0], &hosts[0], &exact[0]),
                    error(&tokens[0], &hosts[0], &fast[0]),
                );
                // Rounding the output to BF16 alone costs about 3e-3.
                assert!(b < 3.6e-3 && b < a * 1.05, "{tag}: fast {b:e}, exact {a:e}");
            }
            same_bits(&format!("{tag} keys"), &exact[1], &fast[1]);
            same_bits(&format!("{tag} values"), &exact[2], &fast[2]);
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_serves_long_contexts_with_split_sums_only() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    for (sums, length, expected) in [
        (AttentionSums::Ordered, 192, 0),
        (AttentionSums::Ordered, 2052, 0),
        (AttentionSums::Split, 191, 0),
        (AttentionSums::Split, 192, 1),
        (AttentionSums::Split, 16384, 1),
        (AttentionSums::Split, 16385, 0),
    ] {
        gpu.set_attention_sums(sums);
        let t = [Token::dense(length)];
        let x = [host(&t[0])];
        let (_, split) = launches("split_attention", || run(&mut gpu, &t, &x, false));
        assert_eq!(split, expected, "{sums:?} {length}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_rows_of_mixed_lengths_match_each_alone() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_attention_sums(AttentionSums::Split);
    // More rows than one launch holds, short ones among them.
    let lengths = [
        2052, 1, 192, 700, 191, 512, 2048, 64, 1024, 300, 1023, 511, 2053, 193, 4100, 1500, 900,
        192, 256, 2000,
    ];
    let tokens = lengths.map(Token::dense);
    let hosts: Vec<Host> = tokens.iter().map(host).collect();
    let alone = run(&mut gpu, &tokens, &hosts, false);
    for used in [2, 3, 8, 16, 20] {
        let together = run(&mut gpu, &tokens[..used], &hosts[..used], true);
        for ((a, b), length) in alone.iter().zip(&together).zip(lengths) {
            for (part, (a, b)) in a.iter().zip(b).enumerate() {
                same_bits(&format!("{used} rows, {length} keys, #{part}"), a, b);
            }
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_sequences_match_one_token_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_attention_sums(AttentionSums::Split);
    for (first, n) in [
        (180, 1),
        (180, 40),
        (190, 2),
        (191, 4),
        (500, 17),
        (1010, 33),
        (2040, 16),
        (2300, 4),
    ] {
        let case = Case::dense(first, n, FORMATS);
        compare(&mut gpu, case, &format!("p{first} n{n}"));
    }
    for (first, n, groups) in [
        (2600, 1, 512),
        (2600, 17, 512),
        (2603, 4, 512),
        (2600, 9, 47),
        (2600, 9, 128),
    ] {
        let case = Case::limited(first, n, FORMATS, groups);
        compare(&mut gpu, case, &format!("p{first} n{n} groups {groups}"));
    }
}

fn compare(gpu: &mut RocmDeviceMemory, case: Case, tag: &str) {
    let tokens = attend(gpu, &SHARED, case, false);
    let joined = attend(gpu, &SHARED, case, true);
    for (index, (a, b)) in tokens.iter().zip(&joined).enumerate() {
        same_bits(&format!("{tag} #{index}"), a, b);
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_keeps_non_finite_values_in_their_row() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_attention_sums(AttentionSums::Split);
    let tokens = [600, 2052, 192, 1100].map(Token::dense);
    let mut hosts: Vec<Host> = tokens.iter().map(host).collect();
    let clean = run(&mut gpu, &tokens, &hosts, true);
    for bad in [f32::NAN, f32::INFINITY] {
        // A key of kv head 1 and a value element of kv head 0, both of row 1.
        hosts[1].keys[(1000 * KV + 1) * D + 5] = bad;
        hosts[1].values[(3 * KV) * D + 9] = bad;
        let dirty = run(&mut gpu, &tokens, &hosts, true);
        for row in [0, 2, 3] {
            same_bits(&format!("{bad} row {row}"), &clean[row][0], &dirty[row][0]);
        }
        for head in 0..HEADS {
            let (was, now) = (&clean[1][0][head * D..][..D], &dirty[1][0][head * D..][..D]);
            if head < HEADS / KV {
                for (j, (was, now)) in was.iter().zip(now).enumerate() {
                    if j == 9 {
                        assert!(!now.is_finite(), "{bad} head {head}: value hidden");
                    } else {
                        assert_eq!(
                            was.to_bits(),
                            now.to_bits(),
                            "{bad} head {head} element {j}"
                        );
                    }
                }
            } else if bad.is_nan() {
                assert!(now.iter().all(|v| v.is_nan()), "head {head}: key hidden");
            }
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_without_scratch_stays_on_the_exact_kernels() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let t = [Token::dense(192)];
    let x = [host(&t[0])];
    let exact = run(&mut gpu, &t, &x, false);
    gpu.exhaust_split_attention_scratch();
    gpu.set_attention_sums(AttentionSums::Split);
    // The second time a request would succeed: the choice stands, so a sequence keeps its bits.
    for _ in 0..2 {
        let (got, split) = launches("split_attention", || run(&mut gpu, &t, &x, false));
        assert_eq!(split, 0, "the split kernel ran without scratch");
        for (part, (a, b)) in exact[0].iter().zip(&got[0]).enumerate() {
            same_bits(&format!("without scratch #{part}"), a, b);
        }
    }
}

/// A cache of fewer rows than the call's context is refused before any kernel is launched, whichever
/// entry a decode step uses.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_refuses_a_cache_shorter_than_the_context() {
    const CONTEXT: u64 = 602;
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let b = &mut gpu;
    b.set_attention_sums(AttentionSums::Split);
    let row_bytes = (KV * D * 4) as u64;
    let cached_row = (KV * D) as u64 * FORMATS.1.stored_bytes();
    let out_bytes = (HEADS * D * 4) as u64;
    let norm = upload(b, &bf16_bytes(&lcg(1, D, 0.5)));
    let norms = GroupedAttentionNorms {
        query: view(&norm, D as u64 * 2),
        key: view(&norm, D as u64 * 2),
    };
    let geometry = ok(GroupedAttentionGeometry::new(
        HEADS as u64,
        KV as u64,
        D as u64,
        64,
        1e-6,
        1e7,
        CONTEXT,
        FORMATS.1,
        FORMATS.0,
    ));
    let gated = upload(b, &f32_bytes(&lcg(3, HEADS * 2 * D, 3.0)));
    let kv = upload(b, &f32_bytes(&lcg(4, KV * D, 3.0)));
    let inputs = || GroupedAttentionInputs {
        gated_query: view(&gated, out_bytes * 2),
        key: view(&kv, row_bytes),
        value: view(&kv, row_bytes),
    };
    let zeros = |rows: u64| stored(FORMATS.1, &vec![0.0; rows as usize * KV * D]);
    let mut full = [(); 2].map(|()| upload(b, &zeros(CONTEXT)));
    // Enough for the short token's own 300 keys, one row less than the context, and too few values only.
    for (keys, values) in [(300, 300), (CONTEXT - 1, CONTEXT - 1), (CONTEXT, 300)] {
        let mut short = [keys, values].map(|rows| upload(b, &zeros(rows)));
        let mut outs = [(); 2].map(|()| upload(b, &f32_bytes(&vec![0.0; HEADS * D])));
        let refused = |result: Result<(), BackendError>, entry: &str| match result {
            Err(BackendError::NumericalSpan {
                operand: NumericalOperand::Cache,
                expected,
                actual,
            }) => {
                assert_eq!(expected, CONTEXT * cached_row, "{entry}");
                assert_eq!(actual, keys.min(values) * cached_row, "{entry}");
            }
            other => panic!("{entry} with {keys} and {values} rows: {other:?}"),
        };
        let ((), split) = launches("split_attention", || {
            let [k, v] = &mut short;
            let [out, other] = &mut outs;
            let cache = GroupedAttentionCache {
                keys: view_mut(k, keys * cached_row),
                values: view_mut(v, values * cached_row),
            };
            let one = b.execute_grouped_attention(
                inputs(),
                norms.reborrow(),
                geometry,
                299,
                cache,
                view_mut(out, out_bytes),
            );
            refused(one, "one token");
            let [full_keys, full_values] = &mut full;
            let mut rows = [
                GroupedAttentionRow {
                    inputs: inputs(),
                    position: 600,
                    cache: GroupedAttentionCache {
                        keys: view_mut(full_keys, CONTEXT * cached_row),
                        values: view_mut(full_values, CONTEXT * cached_row),
                    },
                    output: view_mut(other, out_bytes),
                },
                GroupedAttentionRow {
                    inputs: inputs(),
                    position: 299,
                    cache: GroupedAttentionCache {
                        keys: view_mut(k, keys * cached_row),
                        values: view_mut(v, values * cached_row),
                    },
                    output: view_mut(out, out_bytes),
                },
            ];
            let streams = b.execute_grouped_attention_rows(&norms, geometry, &mut rows);
            refused(streams, "streams");
            let mut rows = outs.each_mut().map(|out| GroupedAttentionSequenceRow {
                inputs: inputs(),
                output: view_mut(out, out_bytes),
            });
            let cache = GroupedAttentionCache {
                keys: view_mut(k, keys * cached_row),
                values: view_mut(v, values * cached_row),
            };
            let sequence =
                b.execute_grouped_attention_sequence(&norms, geometry, 298, &mut rows, cache);
            refused(sequence, "several tokens");
        });
        assert_eq!(split, 0, "{keys} and {values} rows");
    }
}
