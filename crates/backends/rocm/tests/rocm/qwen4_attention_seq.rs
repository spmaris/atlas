use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{RocmAllocation, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Shape {
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary: u64,
    base: f32,
}

fn pack(dtype: StoredDType, values: &[f32]) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

fn same_bits(tag: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{tag}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{tag}: element {i}: {x} vs {y}");
    }
}

type Input = (RocmAllocation, RocmAllocation, RocmAllocation);

fn inputs_of(
    (q, k, v): &Input,
    query: u64,
    row: u64,
) -> GroupedAttentionInputs<'_, RocmAllocation> {
    GroupedAttentionInputs {
        gated_query: view(q, query),
        key: view(k, row),
        value: view(v, row),
    }
}

/// Tokens `first..first + n` of one sequence over caches holding `first` earlier
/// rows: per-token calls or one sequence call; returns every output, then both caches.
fn attend(
    b: &mut RocmDeviceMemory,
    s: &Shape,
    (first, n): (u64, u64),
    (dtype, precision): (StoredDType, ActivationPrecision),
    sequence: bool,
) -> Vec<Vec<f32>> {
    let (heads, kv, hd) = (s.heads, s.kv_heads, s.head_dim);
    let max_context = first + n + 3;
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(GroupedAttentionGeometry::new(
        heads,
        kv,
        hd,
        s.rotary,
        1e-6,
        s.base,
        max_context,
        precision,
        dtype,
    ));
    let norm_q = upload(b, &pack(dtype, &lcg(1, hd as usize, 0.5)));
    let norm_k = upload(b, &pack(dtype, &lcg(2, hd as usize, 0.5)));
    let row = kv * hd;
    let cache_bytes = max_context * row * 4;
    let earlier = |seed: u64| {
        let mut cache = lcg(seed, (first * row) as usize, 1.0);
        cache.resize((max_context * row) as usize, 0.0);
        f32_bytes(&cache)
    };
    let mut keys = upload(b, &earlier(7));
    let mut values = upload(b, &earlier(8));
    let mut inputs = Vec::new();
    let mut outs = Vec::new();
    for r in 0..n {
        let position = first + r;
        inputs.push((
            upload(
                b,
                &f32_bytes(&lcg(100 + position, (heads * 2 * hd) as usize, 3.0)),
            ),
            upload(b, &f32_bytes(&lcg(200 + position, row as usize, 3.0))),
            upload(b, &f32_bytes(&lcg(300 + position, row as usize, 3.0))),
        ));
        outs.push(zeros(b, heads * hd * 4));
    }
    let norms = GroupedAttentionNorms {
        query: view(&norm_q, hd * element),
        key: view(&norm_k, hd * element),
    };
    if sequence {
        let mut rows: Vec<_> = inputs
            .iter()
            .zip(outs.iter_mut())
            .map(|(x, out)| GroupedAttentionSequenceRow {
                inputs: inputs_of(x, heads * 2 * hd * 4, row * 4),
                output: view_mut(out, heads * hd * 4),
            })
            .collect();
        ok(b.execute_grouped_attention_sequence(
            &norms,
            g,
            first,
            &mut rows,
            GroupedAttentionCache {
                keys: view_mut(&mut keys, cache_bytes),
                values: view_mut(&mut values, cache_bytes),
            },
        ));
    } else {
        for (r, (x, out)) in inputs.iter().zip(outs.iter_mut()).enumerate() {
            ok(b.execute_grouped_attention(
                inputs_of(x, heads * 2 * hd * 4, row * 4),
                norms.reborrow(),
                g,
                first + r as u64,
                GroupedAttentionCache {
                    keys: view_mut(&mut keys, cache_bytes),
                    values: view_mut(&mut values, cache_bytes),
                },
                view_mut(out, heads * hd * 4),
            ));
        }
    }
    let mut result: Vec<_> = outs
        .iter()
        .map(|out| read_f32(b, out, (heads * hd) as usize))
        .collect();
    result.push(read_f32(b, &keys, (cache_bytes / 4) as usize));
    result.push(read_f32(b, &values, (cache_bytes / 4) as usize));
    result
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_grouped_attention_sequence_matches_one_token_calls() {
    let mut gpu = open_gpu();
    let shapes = [
        Shape {
            heads: 16,
            kv_heads: 2,
            head_dim: 256,
            rotary: 64,
            base: 1e7,
        },
        // Not a multiple of four: the plain, not the 16-byte, score loop.
        Shape {
            heads: 6,
            kv_heads: 3,
            head_dim: 42,
            rotary: 10,
            base: 10000.0,
        },
    ];
    for s in &shapes {
        // 4200 earlier rows take the chunked softmax passes beyond 4096 positions.
        for first in [5_u64, 4200] {
            for n in 2_u64..=4 {
                for dtype in [StoredDType::F32, StoredDType::Bf16] {
                    for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                        let tokens = attend(&mut gpu, s, (first, n), (dtype, precision), false);
                        let joined = attend(&mut gpu, s, (first, n), (dtype, precision), true);
                        for (index, (a, b)) in tokens.iter().zip(&joined).enumerate() {
                            let tag = format!(
                                "seq {}x{} p{first} n{n} {dtype:?} {precision:?} #{index}",
                                s.heads, s.head_dim
                            );
                            same_bits(&tag, a, b);
                        }
                    }
                }
            }
        }
    }
}

/// Keys `first..first + n` of one sequence into one tail and pooled state
/// already holding earlier data: per-key calls or one sequence call.
fn append(
    b: &mut RocmDeviceMemory,
    (first, n): (u64, u64),
    (dtype, precision): (StoredDType, ActivationPrecision),
    sequence: bool,
) -> Vec<Vec<f32>> {
    let (head_dim, ratio, groups) = (128_u64, 4_u64, 8_u64);
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(Qwen4IndexerGeometry::new(
        4, head_dim, ratio, 64, 1e-6, 1e7, groups, precision, dtype,
    ));
    let norm = upload(b, &pack(dtype, &lcg(3, head_dim as usize, 0.5)));
    let tail_bytes = ratio * head_dim * 4;
    let pooled_bytes = groups * head_dim * 4;
    let mut tail = upload(b, &f32_bytes(&lcg(9, (ratio * head_dim) as usize, 2.0)));
    let mut pooled = upload(b, &f32_bytes(&lcg(10, (groups * head_dim) as usize, 2.0)));
    let keys: Vec<_> = (0..n)
        .map(|r| upload(b, &f32_bytes(&lcg(400 + first + r, head_dim as usize, 3.0))))
        .collect();
    let norm_view = view(&norm, head_dim * element);
    let mut state = Qwen4IndexerKeys {
        tail: view_mut(&mut tail, tail_bytes),
        pooled: view_mut(&mut pooled, pooled_bytes),
    };
    if sequence {
        let views: Vec<_> = keys.iter().map(|k| view(k, head_dim * 4)).collect();
        ok(b.execute_qwen4_indexer_append_sequence(&norm_view, g, first, &views, state));
    } else {
        for (r, key) in keys.iter().enumerate() {
            ok(b.execute_qwen4_indexer_append(
                view(key, head_dim * 4),
                norm_view.reborrow(),
                g,
                first + r as u64,
                state.reborrow(),
            ));
        }
    }
    vec![
        read_f32(b, &tail, (ratio * head_dim) as usize),
        read_f32(b, &pooled, (groups * head_dim) as usize),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_indexer_append_sequence_matches_one_key_calls() {
    let mut gpu = open_gpu();
    // Starts 2 and 3 cross the end of a 4-position group; 0 and 4 start one.
    for first in [0_u64, 2, 3, 4] {
        for n in 2_u64..=4 {
            for dtype in [StoredDType::F32, StoredDType::Bf16] {
                for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                    let keys = append(&mut gpu, (first, n), (dtype, precision), false);
                    let joined = append(&mut gpu, (first, n), (dtype, precision), true);
                    for (index, (a, b)) in keys.iter().zip(&joined).enumerate() {
                        let tag = format!("append p{first} n{n} {dtype:?} {precision:?} #{index}");
                        same_bits(&tag, a, b);
                    }
                }
            }
        }
    }
}
