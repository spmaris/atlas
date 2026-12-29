//! Grouped attention sequences whose blocks serve four query heads of one kv head,
//! and the shapes that keep one head per block, against the one-token calls.

use super::qwen4_attention_seq::{pack, same_bits};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{
    ProfileMode, RocmAllocation, RocmDeviceMemory, profile_entries, set_profile_mode,
};
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

/// Positions whose scores a shared block keeps (`kHeadsCapacity`).
const CAPACITY: u64 = 2304;
const RATIO: u64 = 4;

#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub rotary: u64,
    pub base: f32,
}

/// Eight query heads per kv head, the Qwen4 attention shape.
pub(super) const SHARED: Shape = Shape {
    heads: 16,
    kv_heads: 2,
    head_dim: 256,
    rotary: 64,
    base: 1e7,
};

/// Tokens `first..first + n` of one sequence over caches holding `first` earlier rows.
#[derive(Clone, Copy)]
pub(super) struct Case {
    first: u64,
    n: u64,
    formats: (StoredDType, ActivationPrecision),
    /// Each token attends this many earlier groups and its tail, not every position.
    groups: Option<u64>,
    /// Byte offset of both caches in their allocations.
    offset: u64,
}

impl Case {
    pub(super) fn dense(first: u64, n: u64, formats: (StoredDType, ActivationPrecision)) -> Self {
        Self {
            first,
            n,
            formats,
            groups: None,
            offset: 0,
        }
    }

    pub(super) fn limited(
        first: u64,
        n: u64,
        formats: (StoredDType, ActivationPrecision),
        groups: u64,
    ) -> Self {
        Self {
            groups: Some(groups),
            ..Self::dense(first, n, formats)
        }
    }
}

/// The result of `calls` and how many launches it made of the kernel `name`.
/// The caller holds `sequence_launches`.
pub(super) fn launches<T>(name: &str, calls: impl FnOnce() -> T) -> (T, u64) {
    set_profile_mode(ProfileMode::Calls);
    let result = calls();
    let count = profile_entries()
        .iter()
        .filter(|e| e.name.trim_start_matches('(').split('<').next() == Some(name))
        .map(|e| e.calls)
        .sum();
    set_profile_mode(ProfileMode::Off);
    (result, count)
}

type Input = (RocmAllocation, RocmAllocation, RocmAllocation);

fn inputs_of<'a>(
    (q, k, v): &'a Input,
    query: u64,
    row: u64,
) -> GroupedAttentionInputs<'a, RocmAllocation> {
    GroupedAttentionInputs {
        gated_query: view(q, query),
        key: view(k, row),
        value: view(v, row),
    }
}

/// Every second earlier group, then the newest ones, `count` in all.
fn groups_of(position: u64, count: u64) -> Vec<u32> {
    let complete = (position + 1) / RATIO;
    let spread = (complete - count).min(count);
    (0..count)
        .map(|i| complete - count - spread + i + i.min(spread))
        .map(|g| g as u32)
        .collect()
}

/// The case by per-token calls or one sequence call; returns every output, then both caches.
pub(super) fn attend(
    b: &mut RocmDeviceMemory,
    s: &Shape,
    case: Case,
    sequence: bool,
) -> Vec<Vec<f32>> {
    let Case {
        first,
        n,
        formats: (dtype, precision),
        groups,
        offset,
    } = case;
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
    let width = precision.stored_bytes();
    let cache_bytes = max_context * row * width;
    let earlier = |seed: u64| {
        let mut cache = vec![0.0; (offset / width) as usize];
        cache.extend(lcg(seed, (first * row) as usize, 1.0));
        cache.resize((offset / width + max_context * row) as usize, 0.0);
        stored(precision, &cache)
    };
    let mut keys = upload(b, &earlier(7));
    let mut values = upload(b, &earlier(8));
    let mut inputs = Vec::new();
    let mut outs = Vec::new();
    let mut lists = Vec::new();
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
        if let Some(count) = groups {
            let bytes: Vec<u8> = groups_of(position, count)
                .iter()
                .flat_map(|g| g.to_le_bytes())
                .collect();
            lists.push(upload(b, &bytes));
        }
    }
    let norms = GroupedAttentionNorms {
        query: view(&norm_q, hd * element),
        key: view(&norm_k, hd * element),
    };
    let selections: Vec<_> = (first..)
        .zip(&lists)
        .map(|(position, list)| {
            let count = groups.unwrap_or_default();
            GroupedAttentionSelection {
                groups: view(list, count * 4),
                count,
                ratio: RATIO,
                tail_start: (position + 1) / RATIO * RATIO,
            }
        })
        .collect();
    let cache = GroupedAttentionCache {
        keys: ok(DeviceAllocationViewMut::new(&mut keys, offset, cache_bytes)),
        values: ok(DeviceAllocationViewMut::new(
            &mut values,
            offset,
            cache_bytes,
        )),
    };
    let mut rows: Vec<_> = inputs
        .iter()
        .zip(outs.iter_mut())
        .map(|(x, out)| GroupedAttentionSequenceRow {
            inputs: inputs_of(x, heads * 2 * hd * 4, row * 4),
            output: view_mut(out, heads * hd * 4),
        })
        .collect();
    if sequence && groups.is_some() {
        ok(b.execute_grouped_attention_selected_sequence(
            &norms,
            g,
            first,
            &mut rows,
            &selections,
            cache,
        ));
    } else if sequence {
        ok(b.execute_grouped_attention_sequence(&norms, g, first, &mut rows, cache));
    } else {
        let mut cache = cache;
        let mut selections = selections.into_iter();
        for (position, row) in (first..).zip(rows) {
            let shared = GroupedAttentionCache {
                keys: cache.keys.reborrow(),
                values: cache.values.reborrow(),
            };
            match selections.next() {
                Some(selection) => ok(b.execute_grouped_attention_selected(
                    row.inputs,
                    norms.reborrow(),
                    g,
                    position,
                    selection,
                    shared,
                    row.output,
                )),
                None => ok(b.execute_grouped_attention(
                    row.inputs,
                    norms.reborrow(),
                    g,
                    position,
                    shared,
                    row.output,
                )),
            }
        }
    }
    let mut result: Vec<_> = outs
        .iter()
        .map(|out| read_f32(b, out, (heads * hd) as usize))
        .collect();
    let cached = ((offset + cache_bytes) / width) as usize;
    result.push(read_stored(b, &keys, cached, precision));
    result.push(read_stored(b, &values, cached, precision));
    result
}

/// Compares the sequence call of `case` with the per-token calls and checks which kernel
/// its launches of up to 16 tokens took: `shared` of them four heads per block.
fn check(gpu: &mut RocmDeviceMemory, s: &Shape, case: Case, shared: u64) {
    let kernel = match case.groups {
        Some(_) => "attend_sequence_selected",
        None => "attend_sequence",
    };
    let tag = format!(
        "{}/{}x{} p{} n{} groups {:?} offset {} {:?}",
        s.heads, s.kv_heads, s.head_dim, case.first, case.n, case.groups, case.offset, case.formats
    );
    let tokens = attend(gpu, s, case, false);
    let (joined, took) = launches(&format!("{kernel}_heads"), || attend(gpu, s, case, true));
    assert_eq!(took, shared, "{tag}: shared launches");
    let (again, alone) = launches(kernel, || attend(gpu, s, case, true));
    assert_eq!(
        alone,
        case.n.div_ceil(16) - shared,
        "{tag}: one-head launches"
    );
    for (index, ((a, b), c)) in tokens.iter().zip(&joined).zip(&again).enumerate() {
        same_bits(&format!("{tag} #{index}"), a, b);
        same_bits(&format!("{tag} #{index} again"), a, c);
    }
}

fn formats() -> [(StoredDType, ActivationPrecision); 4] {
    [
        (StoredDType::F32, ActivationPrecision::Bf16),
        (StoredDType::F32, ActivationPrecision::F32),
        (StoredDType::Bf16, ActivationPrecision::Bf16),
        (StoredDType::Bf16, ActivationPrecision::F32),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_shared_head_attention_matches_one_token_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let shape = |heads, kv_heads, head_dim| Shape {
        heads,
        kv_heads,
        head_dim,
        rotary: 10,
        base: 10000.0,
    };
    for formats in formats() {
        // Token counts around one launch table, and four heads per kv head exactly.
        for n in [1_u64, 15, 16, 17] {
            let case = Case::dense(5, n, formats);
            check(&mut gpu, &SHARED, case, n.div_ceil(16));
            check(&mut gpu, &shape(8, 2, 128), case, n.div_ceil(16));
            // Two heads per kv head, and a head size that is not a multiple of four.
            check(&mut gpu, &shape(6, 3, 128), case, 0);
            check(&mut gpu, &shape(16, 2, 42), case, 0);
            // Caches that are not aligned to four elements.
            check(&mut gpu, &SHARED, Case { offset: 4, ..case }, 0);
            // Eight bytes are four elements of a 2-byte cache only.
            let eight = match formats.1 {
                ActivationPrecision::Bf16 => n.div_ceil(16),
                ActivationPrecision::F32 => 0,
            };
            check(&mut gpu, &SHARED, Case { offset: 8, ..case }, eight);
        }
        // `(first, n, shared launches)`: the last token's context is `first + n` positions.
        for (first, n, shared) in [
            // Around the 2048 budget and its tail.
            (2047, 1, 1),
            (2032, 16, 1),
            (2034, 15, 1),
            (2034, 17, 2),
            // Around the capacity; a launch is shared only when all its tokens fit.
            (CAPACITY - 1, 1, 1),
            (CAPACITY, 1, 0),
            (CAPACITY - 16, 16, 1),
            (CAPACITY - 15, 16, 0),
            (CAPACITY - 17, 17, 2),
            (CAPACITY - 17, 18, 1),
        ] {
            check(&mut gpu, &SHARED, Case::dense(first, n, formats), shared);
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_shared_head_selected_attention_matches_one_token_calls() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let narrow = Shape { heads: 6, ..SHARED };
    let narrow = Shape {
        kv_heads: 3,
        ..narrow
    };
    for formats in formats() {
        // A token attends `4 * groups` positions and its `(position + 1) % 4` tail.
        let case = |first, n, groups| Case {
            groups: Some(groups),
            ..Case::dense(first, n, formats)
        };
        // The 2048 budget with every tail length.
        for n in [1_u64, 15, 16, 17] {
            check(&mut gpu, &SHARED, case(2600, n, 512), n.div_ceil(16));
            check(&mut gpu, &narrow, case(2600, n, 512), 0);
            let unaligned = Case {
                offset: 4,
                ..case(2600, n, 512)
            };
            check(&mut gpu, &SHARED, unaligned, 0);
        }
        let full = CAPACITY / RATIO;
        check(&mut gpu, &SHARED, case(2603, 1, full), 1);
        check(&mut gpu, &SHARED, case(2604, 1, full), 0);
        check(&mut gpu, &SHARED, case(2604, 17, full - 1), 2);
        check(&mut gpu, &SHARED, case(2600, 16, full), 0);
        check(&mut gpu, &SHARED, case(2603, 1, full + 1), 0);
    }
}
