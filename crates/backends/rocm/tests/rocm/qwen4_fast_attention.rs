//! Grouped attention in fast arithmetic: against the reference, and that a token's
//! bits do not depend on how its prompt is cut into calls.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, LinearArithmetic, StoredDType};
use atlas_testkit::ok;

const HEADS: u64 = 16;
const KV: u64 = 2;
const HD: u64 = 256;
const RATIO: u64 = 4;
/// F32 values of one output row and of one cache row.
const OUTPUT: u64 = HEADS * HD;
const ROW: u64 = KV * HD;
/// Values behind each output row and rows behind the cache that no call may write.
const GUARD: u64 = 8;
const MARK: f32 = -77.5;

/// Tokens `first..first + n` of one sequence over a cache of `first` earlier rows.
#[derive(Clone, Copy, Debug)]
struct Case {
    first: u64,
    n: u64,
    /// Each token attends this many finished groups and its tail, not every position.
    groups: Option<u64>,
    precision: ActivationPrecision,
    /// Positions the caches are made for; `None` for the case's own context.
    capacity: Option<u64>,
}

/// `count` finished groups spread over the context of `position`, different per position.
fn groups_of(position: u64, count: u64) -> Vec<u32> {
    let complete = (position + 1) / RATIO;
    let skipped = complete - count;
    let shift = position % 7;
    let mut groups: Vec<u32> = (0..count)
        .map(|i| (i + skipped * (i + shift) / (count + 7)) as u32)
        .collect();
    groups.dedup();
    assert_eq!(groups.len() as u64, count);
    groups
}

/// Queries of random values, but heads 0 and 9 repeat the token's own key, so
/// their weight sits on the newest position.
fn token(position: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut query = lcg(1000 + position, (HEADS * 2 * HD) as usize, 3.0);
    let key = lcg(20_000 + position, ROW as usize, 3.0);
    let value = lcg(40_000 + position, ROW as usize, 3.0);
    let hd = HD as usize;
    query[..hd].copy_from_slice(&key[..hd]);
    query[18 * hd..19 * hd].copy_from_slice(&key[hd..]);
    (query, key, value)
}

/// The case in calls of `cuts` tokens, a cut of one through the one-token call.
/// Returns the outputs and both caches, guards included.
fn attend<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    case: Case,
    cuts: &[u64],
) -> [Vec<f32>; 3] {
    ok(try_attend(b, case, cuts))
}

/// `attend`, ending at the first call that fails.
fn try_attend<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    case: Case,
    cuts: &[u64],
) -> Result<[Vec<f32>; 3], BackendError> {
    assert_eq!(cuts.iter().sum::<u64>(), case.n);
    let context = case.first + case.n;
    let capacity = case.capacity.unwrap_or(context);
    let g = ok(GroupedAttentionGeometry::new(
        HEADS,
        KV,
        HD,
        64,
        1e-6,
        1e7,
        capacity,
        case.precision,
        StoredDType::F32,
    ));
    let norm_q = upload(b, &f32_bytes(&lcg(1, HD as usize, 0.5)));
    let norm_k = upload(b, &f32_bytes(&lcg(2, HD as usize, 0.5)));
    let width = case.precision.stored_bytes();
    let earlier = |seed: u64| {
        let mut cache = lcg(seed, (case.first * ROW) as usize, 1.0);
        cache.resize(((capacity + GUARD) * ROW) as usize, MARK);
        stored(case.precision, &cache)
    };
    let mut keys = upload(b, &earlier(7));
    let mut values = upload(b, &earlier(8));
    let mut inputs = Vec::new();
    let mut outs = Vec::new();
    let mut lists = Vec::new();
    for position in case.first..context {
        let (q, k, v) = token(position);
        inputs.push((
            upload(b, &f32_bytes(&q)),
            upload(b, &f32_bytes(&k)),
            upload(b, &f32_bytes(&v)),
        ));
        outs.push(upload(
            b,
            &f32_bytes(&vec![MARK; (OUTPUT + GUARD) as usize]),
        ));
        if let Some(count) = case.groups {
            let list = groups_of(position, count);
            let bytes: Vec<u8> = list.iter().flat_map(|g| g.to_le_bytes()).collect();
            lists.push(upload(b, &bytes));
        }
    }
    let norms = GroupedAttentionNorms {
        query: view(&norm_q, HD * 4),
        key: view(&norm_k, HD * 4),
    };
    let mut at = 0_usize;
    for &cut in cuts {
        let first = case.first + at as u64;
        let end = at + cut as usize;
        let mut rows: Vec<_> = inputs[at..end]
            .iter()
            .zip(&mut outs[at..end])
            .map(|((q, k, v), out)| GroupedAttentionSequenceRow {
                inputs: GroupedAttentionInputs {
                    gated_query: view(q, HEADS * 2 * HD * 4),
                    key: view(k, ROW * 4),
                    value: view(v, ROW * 4),
                },
                output: view_mut(out, OUTPUT * 4),
            })
            .collect();
        let mut selections: Vec<_> = (first..)
            .zip(lists.get(at..end).unwrap_or_default())
            .map(|(position, list)| GroupedAttentionSelection {
                groups: view(list, case.groups.unwrap_or_default() * 4),
                count: case.groups.unwrap_or_default(),
                ratio: RATIO,
                tail_start: (position + 1) / RATIO * RATIO,
            })
            .collect();
        let cache = GroupedAttentionCache {
            keys: view_mut(&mut keys, capacity * ROW * width),
            values: view_mut(&mut values, capacity * ROW * width),
        };
        let called = match (cut, case.groups) {
            (1, None) => {
                let Some(row) = rows.pop() else {
                    unreachable!()
                };
                b.execute_grouped_attention(
                    row.inputs,
                    norms.reborrow(),
                    g,
                    first,
                    cache,
                    row.output,
                )
            }
            (1, Some(_)) => {
                let (Some(row), Some(selection)) = (rows.pop(), selections.pop()) else {
                    unreachable!()
                };
                b.execute_grouped_attention_selected(
                    row.inputs,
                    norms.reborrow(),
                    g,
                    first,
                    selection,
                    cache,
                    row.output,
                )
            }
            (_, None) => b.execute_grouped_attention_sequence(&norms, g, first, &mut rows, cache),
            (_, Some(_)) => b.execute_grouped_attention_selected_sequence(
                &norms,
                g,
                first,
                &mut rows,
                &selections,
                cache,
            ),
        };
        match called {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        at = end;
    }
    let mut output = Vec::new();
    for out in &outs {
        output.extend(read_f32(b, out, (OUTPUT + GUARD) as usize));
    }
    let cached = ((capacity + GUARD) * ROW) as usize;
    Ok([
        output,
        read_stored(b, &keys, cached, case.precision),
        read_stored(b, &values, cached, case.precision),
    ])
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn dense(first: u64, n: u64) -> Case {
    Case {
        first,
        n,
        groups: None,
        precision: ActivationPrecision::Bf16,
        capacity: None,
    }
}

/// Contexts around one span of 64 keys, around the 2048 budget, and long lists
/// over a context past one pass of 512 tokens.
fn cases() -> Vec<Case> {
    let limited = |first, n, groups| Case {
        groups: Some(groups),
        ..dense(first, n)
    };
    vec![
        dense(0, 70),
        dense(63, 33),
        Case {
            precision: ActivationPrecision::F32,
            ..dense(200, 20)
        },
        dense(2030, 21),
        limited(2100, 37, 512),
        limited(300, 40, 9),
        Case {
            precision: ActivationPrecision::F32,
            ..limited(2100, 18, 512)
        },
    ]
}

/// The largest absolute error of each head of each token, over that head's largest value.
fn worst_error(actual: &[f32], expected: &[f32]) -> f32 {
    let row = (OUTPUT + GUARD) as usize;
    let mut worst = 0.0_f32;
    for (a, e) in actual.chunks_exact(row).zip(expected.chunks_exact(row)) {
        let (a, _) = a[..OUTPUT as usize].as_chunks::<{ HD as usize }>();
        let (e, _) = e[..OUTPUT as usize].as_chunks::<{ HD as usize }>();
        for (a, e) in a.iter().zip(e) {
            let size = e.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let error = a
                .iter()
                .zip(e)
                .fold(0.0_f32, |m, (a, e)| m.max((a - e).abs()));
            assert!(error.is_finite());
            worst = worst.max(error / size);
        }
    }
    worst
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_is_close_to_the_reference() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    for case in cases() {
        let before = gpu.fast_attention_engaged();
        let [output, keys, values] = attend(&mut gpu, case, &[case.n]);
        assert_eq!(gpu.fast_attention_engaged(), before + 1, "{case:?}");
        let [expected, expected_keys, expected_values] = attend(&mut cpu, case, &[case.n]);
        // The cache serves later exact calls, so it holds the exact floats; guards too.
        assert!(bits(&keys) == bits(&expected_keys), "{case:?}: keys");
        assert!(bits(&values) == bits(&expected_values), "{case:?}: values");
        let (outputs, _) = output.as_chunks::<{ (OUTPUT + GUARD) as usize }>();
        let (references, _) = expected.as_chunks::<{ (OUTPUT + GUARD) as usize }>();
        for (a, e) in outputs.iter().zip(references) {
            assert_eq!(a[OUTPUT as usize..], e[OUTPUT as usize..], "{case:?}");
        }
        let worst = worst_error(&output, &expected);
        println!("{case:?}: worst relative error {worst}");
        assert!(worst < 0.03, "{case:?}: {worst}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_bits_do_not_depend_on_the_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let mut long = cases();
    // More than one pass over the scratch.
    long.push(dense(100, 530));
    for case in long {
        let whole = attend(&mut gpu, case, &[case.n]).map(|v| bits(&v));
        for cuts in [
            vec![1; case.n as usize],
            vec![case.n - 1, 1],
            vec![1, case.n - 1],
            vec![3, 14, case.n - 17],
        ] {
            let before = gpu.fast_attention_engaged();
            let cut = attend(&mut gpu, case, &cuts).map(|v| bits(&v));
            assert_eq!(
                gpu.fast_attention_engaged() - before,
                cuts.len() as u64,
                "{case:?}: every call takes the fast kernels"
            );
            assert!(cut == whole, "{case:?} in {} calls", cuts.len());
        }
    }
}

/// A list that names every finished group attends what the unselected call attends.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_over_every_group_is_the_unselected_attention() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    // Positions of one tail each, so that one list length covers all their groups.
    for first in [83_u64, 2047] {
        let every = Case {
            groups: Some((first + 1) / RATIO),
            ..dense(first, 4)
        };
        let a = attend(&mut gpu, every, &[4]).map(|v| bits(&v));
        let b = attend(&mut gpu, dense(first, 4), &[4]).map(|v| bits(&v));
        assert!(a == b, "first {first}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_precise_attention_does_not_use_the_fast_kernels() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    let case = dense(63, 33);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = attend(&mut gpu, case, &[case.n]).map(|v| bits(&v));
    gpu.set_linear_arithmetic(LinearArithmetic::Precise);
    let before = gpu.fast_attention_engaged();
    let precise = attend(&mut gpu, case, &[case.n]).map(|v| bits(&v));
    let single = attend(&mut gpu, case, &[1; 33]).map(|v| bits(&v));
    assert_eq!(gpu.fast_attention_engaged(), before);
    let reference = attend(&mut cpu, case, &[case.n]).map(|v| bits(&v));
    assert!(precise == reference && single == reference);
    assert!(
        fast[0] != reference[0],
        "the fast kernels round differently"
    );
}

/// The device budget is made from the API's figure, so it has to be the
/// kernels' own.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_scratch_is_the_budgeted_one() {
    let gpu = open_gpu();
    let shapes = [
        (HEADS, KV, HD, RATIO),
        (8, 1, HD, RATIO),
        // Not served: the head size, the group ratio, too many heads.
        (HEADS, KV, 128, RATIO),
        (HEADS, KV, HD, 8),
        (18, KV, HD, RATIO),
    ];
    for (heads, kv_heads, head_dim, ratio) in shapes {
        for rows in [0, 1, 4096, 4097, 81_920, 200_000, 1 << 24] {
            let budgeted =
                atlas_backend::fast_attention_scratch_bytes(rows, heads, kv_heads, head_dim, ratio);
            let native =
                gpu.native_fast_attention_scratch_bytes(rows, heads, kv_heads, head_dim, ratio);
            assert_eq!(
                budgeted,
                Some(native),
                "{rows} rows, {heads}/{kv_heads}x{head_dim} ratio {ratio}"
            );
        }
    }
}

/// The first call takes the scratch of the whole capacity, so that a filling
/// context never replaces it; its size changes no bit.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_scratch_is_sized_for_the_capacity() {
    let _launches = sequence_launches();
    let capacity = 4 * FAST_ATTENTION_SCRATCH_STEP_ROWS;
    let whole = fast_attention_scratch_bytes(capacity, HEADS, KV, HD, RATIO);
    let mut roomy = open_gpu();
    roomy.set_linear_arithmetic(LinearArithmetic::Fast);
    // Its caches end with each call's context, so it holds less.
    let mut tight = open_gpu();
    tight.set_linear_arithmetic(LinearArithmetic::Fast);
    assert_eq!(roomy.held_fast_attention_scratch_bytes(), 0);
    for first in [0, 4100, 8200] {
        let case = dense(first, 20);
        let spacious = Case {
            capacity: Some(capacity),
            ..case
        };
        let before = roomy.fast_attention_engaged();
        let actual = attend(&mut roomy, spacious, &[case.n]).map(|v| bits(&v));
        assert_eq!(roomy.fast_attention_engaged(), before + 1, "first {first}");
        assert_eq!(
            Some(roomy.held_fast_attention_scratch_bytes()),
            whole,
            "first {first}"
        );
        let expected = attend(&mut tight, case, &[case.n]).map(|v| bits(&v));
        assert!(Some(tight.held_fast_attention_scratch_bytes()) < whole);
        // The roomy caches are longer; they agree as far as the tight ones go.
        for (a, e) in actual.iter().zip(&expected) {
            assert!(a.starts_with(e), "first {first}");
        }
    }
}

/// A call without its scratch: it returns the error, runs no fast kernel, and
/// the next one gives the bits of a backend that never failed.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_attention_without_its_scratch_fails_and_tries_again() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let spacious = |steps: u64| Case {
        capacity: Some(steps * FAST_ATTENTION_SCRATCH_STEP_ROWS),
        ..dense(4100, 20)
    };
    let bytes_for = |case: Case| {
        let rows = case.capacity.unwrap_or(case.first + case.n);
        fast_attention_scratch_bytes(rows, HEADS, KV, HD, RATIO)
    };
    // The first use, a larger capacity that cannot be had, and one whose
    // smaller predecessor cannot be given back.
    for (case, fails) in [
        (dense(0, 20), DeviceMemoryOperation::Allocate),
        (spacious(3), DeviceMemoryOperation::Allocate),
        (spacious(5), DeviceMemoryOperation::Release),
    ] {
        let held = gpu.held_fast_attention_scratch_bytes();
        let before = gpu.fast_attention_engaged();
        gpu.fail_next_fast_attention_scratch(fails);
        match try_attend(&mut gpu, case, &[case.n]) {
            Err(BackendError::PromptAttentionCopy {
                byte_len,
                operation,
                ..
            }) => {
                assert_eq!(operation, fails, "{case:?}");
                let expected = match fails {
                    DeviceMemoryOperation::Release => Some(held),
                    _ => bytes_for(case),
                };
                assert_eq!(Some(byte_len), expected, "{case:?}");
            }
            Err(error) => panic!("{case:?}: {error}"),
            Ok(_) => panic!("{case:?}: computed without its scratch"),
        }
        assert_eq!(gpu.fast_attention_engaged(), before, "{case:?}");
        // Only a copy that was not given back is still held.
        let left = match fails {
            DeviceMemoryOperation::Release => held,
            _ => 0,
        };
        assert_eq!(gpu.held_fast_attention_scratch_bytes(), left, "{case:?}");
        let again = attend(&mut gpu, case, &[case.n]).map(|v| bits(&v));
        assert_eq!(gpu.fast_attention_engaged(), before + 1, "{case:?}");
        assert_eq!(
            Some(gpu.held_fast_attention_scratch_bytes()),
            bytes_for(case),
            "{case:?}"
        );
        let mut fresh = open_gpu();
        fresh.set_linear_arithmetic(LinearArithmetic::Fast);
        let expected = attend(&mut fresh, case, &[case.n]).map(|v| bits(&v));
        assert!(again == expected, "{case:?}");
    }
}
