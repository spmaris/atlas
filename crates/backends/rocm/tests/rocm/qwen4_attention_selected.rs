use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Case {
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    rotary: u64,
    /// Selected groups of `ratio` keys each, then `tail_start..=position`.
    count: u64,
    ratio: u64,
    tail_start: u64,
    position: u64,
}

/// One token at `position` over caches filled beforehand; returns the output and both caches.
fn run<B: Dev + GroupedAttentionExecutionBackend>(b: &mut B, c: &Case) -> Vec<Vec<f32>> {
    let (heads, kv, hd) = (c.heads, c.kv_heads, c.head_dim);
    let max_context = c.position + 1;
    let g = ok(GroupedAttentionGeometry::new(
        heads,
        kv,
        hd,
        c.rotary,
        1e-6,
        10000.0,
        max_context,
        ActivationPrecision::Bf16,
        StoredDType::F32,
    ));
    let cache_count = (max_context * kv * hd) as usize;
    let precision = g.precision();
    let cache_bytes = cache_count as u64 * precision.stored_bytes();
    let mut keys = upload(b, &stored(precision, &lcg(1, cache_count, 3.0)));
    let mut values = upload(b, &stored(precision, &lcg(2, cache_count, 3.0)));
    let norm_q = upload(b, &f32_bytes(&lcg(3, hd as usize, 0.5)));
    let norm_k = upload(b, &f32_bytes(&lcg(4, hd as usize, 0.5)));
    let q = upload(b, &f32_bytes(&lcg(5, (heads * 2 * hd) as usize, 3.0)));
    let k = upload(b, &f32_bytes(&lcg(6, (kv * hd) as usize, 3.0)));
    let v = upload(b, &f32_bytes(&lcg(7, (kv * hd) as usize, 3.0)));
    // Ascending groups spread over all of them up to `tail_start`, so the selected rows have gaps.
    let groups = c.tail_start / c.ratio;
    let bytes: Vec<u8> = (0..c.count)
        .flat_map(|n| ((n * groups / c.count) as u32).to_le_bytes())
        .collect();
    let selected = upload(b, &bytes);
    let mut out = zeros(b, heads * hd * 4);
    ok(b.execute_grouped_attention_selected(
        GroupedAttentionInputs {
            gated_query: view(&q, heads * 2 * hd * 4),
            key: view(&k, kv * hd * 4),
            value: view(&v, kv * hd * 4),
        },
        GroupedAttentionNorms {
            query: view(&norm_q, hd * 4),
            key: view(&norm_k, hd * 4),
        },
        g,
        c.position,
        GroupedAttentionSelection {
            groups: view(&selected, c.count * 4),
            count: c.count,
            ratio: c.ratio,
            tail_start: c.tail_start,
        },
        GroupedAttentionCache {
            keys: view_mut(&mut keys, cache_bytes),
            values: view_mut(&mut values, cache_bytes),
        },
        view_mut(&mut out, heads * hd * 4),
    ));
    vec![
        read_f32(b, &out, (heads * hd) as usize),
        read_stored(b, &keys, cache_count, precision),
        read_stored(b, &values, cache_count, precision),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_selected_grouped_attention_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // (heads, kv_heads, head_dim, rotary, count, ratio, tail_start, position)
    for (heads, kv_heads, head_dim, rotary, count, ratio, tail_start, position) in [
        // Short, the current position last in the tail, then inside the last selected group.
        (4_u64, 2_u64, 8_u64, 4_u64, 3_u64, 4_u64, 24_u64, 25_u64),
        (4, 2, 6, 4, 6, 4, 24, 23),
        // Past 2,048 attended rows with every score cached, with each remainder of a value batch.
        (16, 2, 256, 64, 512, 4, 3000, 3000),
        (16, 2, 256, 64, 512, 4, 3400, 3412),
        (6, 3, 40, 10, 512, 4, 2056, 2058),
        (4, 2, 8, 4, 513, 4, 2400, 2402),
        // One under, at and over one and two value batches of 64: 60 or 124 selected keys and a tail.
        (4, 2, 8, 4, 15, 4, 400, 402),
        (4, 2, 8, 4, 15, 4, 400, 403),
        (4, 2, 8, 4, 15, 4, 400, 404),
        (16, 2, 256, 64, 31, 4, 400, 402),
        (16, 2, 256, 64, 31, 4, 400, 403),
        (16, 2, 256, 64, 31, 4, 400, 404),
        // One under, at and over the LDS limit of 4,096 rows.
        (4, 2, 8, 4, 1000, 4, 4400, 4494),
        (4, 2, 8, 4, 1000, 4, 4400, 4495),
        (4, 2, 8, 4, 1000, 4, 4400, 4496),
        (4, 2, 8, 4, 1100, 4, 4600, 4606),
    ] {
        let case = Case {
            heads,
            kv_heads,
            head_dim,
            rotary,
            count,
            ratio,
            tail_start,
            position,
        };
        let g = run(&mut gpu, &case);
        let c = run(&mut cpu, &case);
        for (index, (gv, cv)) in g.iter().zip(&c).enumerate() {
            let tag = format!(
                "selected {heads}/{kv_heads}x{head_dim} {count}x{ratio}+{tail_start}..={position} #{index}"
            );
            let d = diff(&tag, gv, cv);
            assert!(d.max_abs <= 1e-3, "{tag}");
        }
    }
}
