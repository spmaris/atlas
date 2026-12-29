use super::qwen4_attention_heads::{Case, SHARED, Shape, attend};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

pub(super) fn pack(dtype: StoredDType, values: &[f32]) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

pub(super) fn same_bits(tag: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{tag}: length");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{tag}: element {i}: {x} vs {y}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_grouped_attention_sequence_matches_one_token_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let shapes = [
        SHARED,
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
                        let case = Case::dense(first, n, (dtype, precision));
                        let tokens = attend(&mut gpu, s, case, false);
                        let joined = attend(&mut gpu, s, case, true);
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
    let pooled_bytes = groups * head_dim * precision.stored_bytes();
    let mut tail = upload(b, &f32_bytes(&lcg(9, (ratio * head_dim) as usize, 2.0)));
    let earlier = lcg(10, (groups * head_dim) as usize, 2.0);
    let mut pooled = upload(b, &stored(precision, &earlier));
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
        read_stored(b, &pooled, (groups * head_dim) as usize, precision),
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

/// How `chain` makes its calls.
#[derive(Clone, Copy)]
enum Calls {
    /// One token at a time, each call finished before the next.
    Single,
    /// The batched calls back to back.
    Batched,
}

/// Projections of `ROWS` tokens, the append of their indexer keys and their
/// attention, of distinct streams or (`sequence`) of one stream; returns every
/// output, indexer state and cache.
fn chain(b: &mut RocmDeviceMemory, sequence: bool, calls: Calls) -> Vec<Vec<f32>> {
    const ROWS: usize = 3;
    const FIRST: u64 = 6;
    const COLUMNS: u64 = 2048;
    let (heads, kv, hd) = (4_u64, 2_u64, 128_u64);
    let (ratio, groups, capacity) = (4_u64, 4_u64, 16_u64);
    let (dtype, precision) = (StoredDType::Bf16, ActivationPrecision::Bf16);
    let attention = ok(GroupedAttentionGeometry::new(
        heads, kv, hd, 64, 1e-6, 1e7, capacity, precision, dtype,
    ));
    let indexer = ok(Qwen4IndexerGeometry::new(
        4, hd, ratio, 64, 1e-6, 1e7, groups, precision, dtype,
    ));
    // Gated query, key, value and indexer key.
    let widths = [heads * 2 * hd, kv * hd, kv * hd, hd];
    let matrices: Vec<_> = (20_u64..)
        .zip(widths)
        .map(|(seed, rows)| {
            let values = lcg(seed, (rows * COLUMNS) as usize, 0.1);
            upload(b, &bf16_bytes(&values))
        })
        .collect();
    let norm = upload(b, &bf16_bytes(&lcg(1, hd as usize, 0.5)));
    let xs: Vec<_> = (0..ROWS as u64)
        .map(|r| upload(b, &f32_bytes(&lcg(100 + r, COLUMNS as usize, 2.0))))
        .collect();
    let mut projected: Vec<Vec<_>> = (0..ROWS)
        .map(|_| widths.iter().map(|w| zeros(b, w * 4)).collect())
        .collect();
    let mut outs: Vec<_> = (0..ROWS).map(|_| zeros(b, heads * hd * 4)).collect();
    let width = precision.stored_bytes();
    let cache_bytes = capacity * kv * hd * width;
    let state_bytes = [
        cache_bytes,
        cache_bytes,
        ratio * hd * 4,
        groups * hd * width,
    ];
    // Keys, values and pooled keys are stored rows; the tail stays F32.
    let element = [precision, precision, ActivationPrecision::F32, precision];
    let streams = if sequence { 1 } else { ROWS };
    let mut states: Vec<Vec<_>> = (0..streams as u64)
        .map(|s| {
            (50 + 10 * s..)
                .zip(state_bytes.into_iter().zip(element))
                .map(|(seed, (bytes, e))| {
                    let count = (bytes / e.stored_bytes()) as usize;
                    upload(b, &stored(e, &lcg(seed, count, 1.0)))
                })
                .collect()
        })
        .collect();
    let inputs: Vec<_> = xs.iter().map(|x| view(x, COLUMNS * 4)).collect();
    let mut segments: Vec<_> = projected
        .iter_mut()
        .flat_map(|row| row.iter_mut().zip(&matrices).zip(widths))
        .map(|((out, w), rows)| SequentialLinearSegment {
            weights: view(w, rows * COLUMNS * 2),
            row_scales: None,
            output_features: rows,
            output: view_mut(out, rows * 4),
        })
        .collect();
    ok(b.execute_sequential_linear_group_rows(&inputs, &mut segments, COLUMNS, dtype, precision));
    drop(segments);
    let norm_view = view(&norm, hd * 2);
    let norms = GroupedAttentionNorms {
        query: view(&norm, hd * 2),
        key: view(&norm, hd * 2),
    };
    let inputs_at = |r: usize| GroupedAttentionInputs {
        gated_query: view(&projected[r][0], widths[0] * 4),
        key: view(&projected[r][1], widths[1] * 4),
        value: view(&projected[r][2], widths[2] * 4),
    };
    let key_at = |r: usize| view(&projected[r][3], hd * 4);
    match (calls, sequence) {
        (Calls::Single, _) => {
            ok(b.wait());
            for (r, out) in outs.iter_mut().enumerate() {
                let position = FIRST + if sequence { r as u64 } else { 0 };
                let [keys, values, tail, pooled] =
                    states[if sequence { 0 } else { r }].as_mut_slice()
                else {
                    unreachable!("four state buffers");
                };
                let state = Qwen4IndexerKeys {
                    tail: view_mut(tail, state_bytes[2]),
                    pooled: view_mut(pooled, state_bytes[3]),
                };
                ok(b.execute_qwen4_indexer_append(
                    key_at(r),
                    norm_view.reborrow(),
                    indexer,
                    position,
                    state,
                ));
                ok(b.wait());
                ok(b.execute_grouped_attention(
                    inputs_at(r),
                    norms.reborrow(),
                    attention,
                    position,
                    GroupedAttentionCache {
                        keys: view_mut(keys, cache_bytes),
                        values: view_mut(values, cache_bytes),
                    },
                    view_mut(out, heads * hd * 4),
                ));
                ok(b.wait());
            }
        }
        (Calls::Batched, true) => {
            let [keys, values, tail, pooled] = states[0].as_mut_slice() else {
                unreachable!("four state buffers");
            };
            let index_keys: Vec<_> = (0..ROWS).map(key_at).collect();
            let mut rows: Vec<_> = outs
                .iter_mut()
                .enumerate()
                .map(|(r, out)| GroupedAttentionSequenceRow {
                    inputs: inputs_at(r),
                    output: view_mut(out, heads * hd * 4),
                })
                .collect();
            let state = Qwen4IndexerKeys {
                tail: view_mut(tail, state_bytes[2]),
                pooled: view_mut(pooled, state_bytes[3]),
            };
            let cache = GroupedAttentionCache {
                keys: view_mut(keys, cache_bytes),
                values: view_mut(values, cache_bytes),
            };
            ok(b.execute_qwen4_indexer_append_sequence(
                &norm_view,
                indexer,
                FIRST,
                &index_keys,
                state,
            ));
            ok(b.execute_grouped_attention_sequence(&norms, attention, FIRST, &mut rows, cache));
        }
        (Calls::Batched, false) => {
            let mut appends = Vec::new();
            let mut rows = Vec::new();
            for (r, (state, out)) in states.iter_mut().zip(outs.iter_mut()).enumerate() {
                let [keys, values, tail, pooled] = state.as_mut_slice() else {
                    unreachable!("four state buffers");
                };
                appends.push(Qwen4IndexerAppendRow {
                    key: key_at(r),
                    position: FIRST,
                    state: Qwen4IndexerKeys {
                        tail: view_mut(tail, state_bytes[2]),
                        pooled: view_mut(pooled, state_bytes[3]),
                    },
                });
                rows.push(GroupedAttentionRow {
                    inputs: inputs_at(r),
                    position: FIRST,
                    cache: GroupedAttentionCache {
                        keys: view_mut(keys, cache_bytes),
                        values: view_mut(values, cache_bytes),
                    },
                    output: view_mut(out, heads * hd * 4),
                });
            }
            ok(b.execute_qwen4_indexer_append_rows(&norm_view, indexer, &mut appends));
            ok(b.execute_grouped_attention_rows(&norms, attention, &mut rows));
        }
    }
    let mut result: Vec<_> = outs
        .iter()
        .map(|out| read_f32(b, out, (heads * hd) as usize))
        .collect();
    for state in &states {
        for (a, (bytes, e)) in state.iter().zip(state_bytes.into_iter().zip(element)) {
            result.push(read_stored(b, a, (bytes / e.stored_bytes()) as usize, e));
        }
    }
    result
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_attention_beside_the_indexer_append_matches_finished_calls() {
    let _count = early_gate_count();
    let _launches = sequence_launches();
    const ATTEMPTS: usize = 8;
    const MAX_ATTEMPTS: usize = 64;
    let mut gpu = open_gpu();
    for sequence in [false, true] {
        let single = chain(&mut gpu, sequence, Calls::Single);
        // Launches of other test threads can come between the two and restore the full wait, so only one attempt has
        // to overlap them; every attempt must match. More than `ATTEMPTS` run only while none has overlapped.
        let mut overlapped = false;
        for attempt in 0..MAX_ATTEMPTS {
            if overlapped && attempt >= ATTEMPTS {
                break;
            }
            let before = gpu.flow_early_gates_engaged();
            let batched = chain(&mut gpu, sequence, Calls::Batched);
            overlapped |= gpu.flow_early_gates_engaged() > before;
            assert_eq!(single.len(), batched.len());
            for (index, (a, b)) in single.iter().zip(&batched).enumerate() {
                same_bits(
                    &format!("sequence {sequence} attempt {attempt} #{index}"),
                    a,
                    b,
                );
            }
        }
        assert!(
            overlapped,
            "sequence {sequence}: the attention never ran beside the append"
        );
    }
}
