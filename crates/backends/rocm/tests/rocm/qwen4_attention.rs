use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Case {
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary: u64,
    base: f32,
    tokens: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
}

/// Feeds `tokens` consecutive positions; returns the output of the last
/// position, an early one, and both caches.
fn run<B: Dev + GroupedAttentionExecutionBackend>(b: &mut B, c: &Case) -> Vec<Vec<f32>> {
    let (heads, kv, hd) = (c.heads, c.kv_heads, c.head_dim);
    let element = if c.dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(GroupedAttentionGeometry::new(
        heads,
        kv,
        hd,
        c.rotary,
        1e-6,
        c.base,
        c.tokens,
        c.precision,
        c.dtype,
    ));
    let pack = |values: &[f32]| {
        if c.dtype == StoredDType::F32 {
            f32_bytes(values)
        } else {
            bf16_bytes(values)
        }
    };
    let norm_q = upload(b, &pack(&lcg(1, hd as usize, 0.5)));
    let norm_k = upload(b, &pack(&lcg(2, hd as usize, 0.5)));
    let cached = (c.tokens * kv * hd) as usize;
    let cache_bytes = c.tokens * kv * hd * c.precision.stored_bytes();
    let mut keys = zeros(b, cache_bytes);
    let mut values = zeros(b, cache_bytes);
    let mut outputs = Vec::new();
    for position in 0..c.tokens {
        let q = upload(
            b,
            &f32_bytes(&lcg(100 + position, (heads * 2 * hd) as usize, 3.0)),
        );
        let k = upload(b, &f32_bytes(&lcg(200 + position, (kv * hd) as usize, 3.0)));
        let v = upload(b, &f32_bytes(&lcg(300 + position, (kv * hd) as usize, 3.0)));
        let mut out = zeros(b, heads * hd * 4);
        ok(b.execute_grouped_attention(
            GroupedAttentionInputs {
                gated_query: view(&q, heads * 2 * hd * 4),
                key: view(&k, kv * hd * 4),
                value: view(&v, kv * hd * 4),
            },
            GroupedAttentionNorms {
                query: view(&norm_q, hd * element),
                key: view(&norm_k, hd * element),
            },
            g,
            position,
            GroupedAttentionCache {
                keys: view_mut(&mut keys, cache_bytes),
                values: view_mut(&mut values, cache_bytes),
            },
            view_mut(&mut out, heads * hd * 4),
        ));
        if position == 3 || position + 1 == c.tokens {
            outputs.push(read_f32(b, &out, (heads * hd) as usize));
        }
    }
    outputs.push(read_stored(b, &keys, cached, c.precision));
    outputs.push(read_stored(b, &values, cached, c.precision));
    outputs
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_grouped_attention_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // The 300-token cases cross the 256-position chunk of the softmax passes.
    for (heads, kv_heads, head_dim, rotary, base, tokens) in [
        (4_u64, 2_u64, 8_u64, 4_u64, 10000.0_f32, 6_u64),
        (6, 3, 40, 10, 10000.0, 9),
        (16, 2, 256, 64, 1e7, 300),
    ] {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let case = Case {
                    heads,
                    kv_heads,
                    head_dim,
                    rotary,
                    base,
                    tokens,
                    dtype,
                    precision,
                };
                let g = run(&mut gpu, &case);
                let c = run(&mut cpu, &case);
                for (index, (gv, cv)) in g.iter().zip(&c).enumerate() {
                    let tag = format!(
                        "attn {heads}/{kv_heads}x{head_dim} r{rotary} t{tokens} {dtype:?} {precision:?} #{index}"
                    );
                    let d = diff(&tag, gv, cv);
                    assert!(d.max_abs <= 1e-3, "{tag}");
                }
            }
        }
    }
}
