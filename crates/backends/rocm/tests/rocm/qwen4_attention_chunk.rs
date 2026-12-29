//! The indexer scores and selected-group attention of a chunk of one sequence
//! against the one-row calls, on ROCm and the CPU reference.

use super::qwen4_attention_heads::launches;
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

/// Two heads per kv head take one head per block, four share one.
const HEADS: [u64; 2] = [4, 8];
const KV: u64 = 2;
const HD: u64 = 128;
const RATIO: u64 = 4;
const BUDGET: u64 = 4;
/// Groups of the longest context a case reaches.
const GROUPS: u64 = 12;
const CAPACITY: u64 = GROUPS * RATIO;

fn pack(dtype: StoredDType, values: &[f32]) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// The groups a row attends: every complete one, or past the budget a spread of
/// `BUDGET` of them ending at the newest, so a group completing mid-chunk is used.
fn groups_of(position: u64) -> Vec<u32> {
    let complete = (position + 1) / RATIO;
    let first = complete.saturating_sub(BUDGET);
    let skip = u64::from(complete > BUDGET);
    (first..complete)
        .map(|g| if g == first { g - skip } else { g })
        .map(|g| g as u32)
        .collect()
}

/// Rows `first..first + n`: their scores, then the attention outputs and both
/// caches, from one call of each kind for all rows or one per row.
fn run<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    heads: u64,
    (first, n): (u64, u64),
    (dtype, precision): (StoredDType, ActivationPrecision),
    batched: bool,
) -> Vec<Vec<f32>> {
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let indexer = ok(Qwen4IndexerGeometry::new(
        heads, HD, RATIO, 64, 1e-6, 1e7, GROUPS, precision, dtype,
    ));
    let attention = ok(GroupedAttentionGeometry::new(
        heads, KV, HD, 64, 1e-6, 1e7, CAPACITY, precision, dtype,
    ));
    let norm = upload(b, &pack(dtype, &lcg(1, HD as usize, 0.5)));
    let width = precision.stored_bytes();
    let pooled = upload(b, &stored(precision, &lcg(2, (GROUPS * HD) as usize, 1.0)));
    let mut activation =
        |seed: u64, count: u64| upload(b, &f32_bytes(&lcg(seed, count as usize, 3.0)));
    let inputs: Vec<_> = (0..n)
        .map(|r| {
            (
                activation(100 + r, heads * 2 * HD),
                activation(200 + r, KV * HD),
                activation(300 + r, KV * HD),
                activation(400 + r, heads * HD),
            )
        })
        .collect();
    let cached = (CAPACITY * KV * HD) as usize;
    let cache_bytes = CAPACITY * KV * HD * width;
    let earlier = |seed| lcg(seed, cached, 1.0);
    let mut keys = upload(b, &stored(precision, &earlier(3)));
    let mut values = upload(b, &stored(precision, &earlier(4)));
    let lists: Vec<_> = (0..n)
        .map(|r| {
            let groups = groups_of(first + r);
            let bytes: Vec<u8> = groups.iter().flat_map(|g| g.to_le_bytes()).collect();
            let tail = (first + r + 1) / RATIO * RATIO;
            (upload(b, &bytes), groups.len() as u64, tail)
        })
        .collect();
    let row_bytes = GROUPS * 4;
    let mut scores = upload(b, &f32_bytes(&vec![-1.0; (n * GROUPS) as usize]));
    let mut outs: Vec<_> = (0..n).map(|_| zeros(b, heads * HD * 4)).collect();
    let norm_view = view(&norm, HD * element);
    let norms = GroupedAttentionNorms {
        query: view(&norm, HD * element),
        key: view(&norm, HD * element),
    };
    let queries: Vec<_> = inputs.iter().map(|i| view(&i.3, heads * HD * 4)).collect();
    let selections: Vec<_> = lists
        .iter()
        .map(|(groups, count, tail_start)| GroupedAttentionSelection {
            groups: view(groups, count * 4),
            count: *count,
            ratio: RATIO,
            tail_start: *tail_start,
        })
        .collect();
    let mut rows: Vec<_> = inputs
        .iter()
        .zip(outs.iter_mut())
        .map(|(i, out)| GroupedAttentionSequenceRow {
            inputs: GroupedAttentionInputs {
                gated_query: view(&i.0, heads * 2 * HD * 4),
                key: view(&i.1, KV * HD * 4),
                value: view(&i.2, KV * HD * 4),
            },
            output: view_mut(out, heads * HD * 4),
        })
        .collect();
    let cache = GroupedAttentionCache {
        keys: view_mut(&mut keys, cache_bytes),
        values: view_mut(&mut values, cache_bytes),
    };
    if batched {
        ok(b.execute_qwen4_indexer_score_sequence(
            &queries,
            &norm_view,
            indexer,
            first,
            &view(&pooled, GROUPS * HD * width),
            view_mut(&mut scores, n * row_bytes),
        ));
        ok(b.execute_grouped_attention_selected_sequence(
            &norms,
            attention,
            first,
            &mut rows,
            &selections,
            cache,
        ));
    } else {
        let mut cache = cache;
        for (r, ((row, selection), query)) in
            rows.into_iter().zip(selections).zip(&queries).enumerate()
        {
            let position = first + r as u64;
            ok(b.execute_qwen4_indexer_score(
                query.reborrow(),
                norm_view.reborrow(),
                indexer,
                position,
                view(&pooled, GROUPS * HD * width),
                ok(DeviceAllocationViewMut::new(
                    &mut scores,
                    r as u64 * row_bytes,
                    row_bytes,
                )),
            ));
            ok(b.execute_grouped_attention_selected(
                row.inputs,
                norms.reborrow(),
                attention,
                position,
                selection,
                GroupedAttentionCache {
                    keys: cache.keys.reborrow(),
                    values: cache.values.reborrow(),
                },
                row.output,
            ));
        }
    }
    let mut results = vec![read_f32(b, &scores, (n * GROUPS) as usize)];
    results.extend(
        outs.iter()
            .map(|out| read_f32(b, out, (heads * HD) as usize)),
    );
    results.push(read_stored(b, &keys, cached, precision));
    results.push(read_stored(b, &values, cached, precision));
    results
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_chunk_scores_and_selected_attention_match_one_row_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // Below the budget of 4 groups, crossing it mid-chunk, above it with a group
    // completing mid-chunk, and more rows than one launch table holds.
    for (first, n) in [(5_u64, 6_u64), (15, 8), (25, 6), (14, 18)] {
        for heads in HEADS {
            for dtype in [StoredDType::F32, StoredDType::Bf16] {
                for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                    let tag = format!("chunk h{heads} p{first} n{n} {dtype:?} {precision:?}");
                    let one = run(&mut gpu, heads, (first, n), (dtype, precision), false);
                    let (joined, shared) = launches("attend_sequence_selected_heads", || {
                        run(&mut gpu, heads, (first, n), (dtype, precision), true)
                    });
                    assert_eq!(shared > 0, heads == 8, "{tag}: shared launches {shared}");
                    let host = run(&mut cpu, heads, (first, n), (dtype, precision), true);
                    let single = run(&mut cpu, heads, (first, n), (dtype, precision), false);
                    for (index, ((a, b), (c, d))) in one
                        .iter()
                        .zip(&joined)
                        .zip(host.iter().zip(&single))
                        .enumerate()
                    {
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert!(bits(a) == bits(b), "{tag} #{index}: ROCm batched differs");
                        assert!(bits(c) == bits(d), "{tag} #{index}: CPU batched differs");
                        let close = diff(&format!("{tag} #{index}"), b, c);
                        assert!(close.max_abs <= 1e-3, "{tag} #{index}");
                    }
                }
            }
        }
    }
}
