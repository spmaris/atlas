//! Attention with its keys and values in pinned host rows against the same with
//! them on the card, bit for bit, through every entry that takes them.

use super::qwen4_attention_heads::launches;
use super::qwen4_stored_digest::{Case, LENGTHS, attend_in};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{RocmAllocation, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, AttentionSums, LinearArithmetic, StoredDType};
use atlas_testkit::ok;

type Make = fn(&mut RocmDeviceMemory, &[u8]) -> RocmAllocation;

fn host_upload(gpu: &mut RocmDeviceMemory, bytes: &[u8]) -> RocmAllocation {
    let mut rows = ok(gpu.allocate_host_rows(bytes.len() as u64));
    ok(gpu.populate_device_allocation_from_host(&mut rows, 0, bytes));
    rows
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn compare(gpu: &mut RocmDeviceMemory, case: Case) {
    let (output, caches) = attend_in(gpu, case, upload);
    let (host_output, host_caches) = attend_in(gpu, case, host_upload);
    assert!(bits(&output) == bits(&host_output), "{case:?}: output");
    assert!(bits(&caches) == bits(&host_caches), "{case:?}: caches");
}

/// Every boundary length, dense and selected, in both cache formats.
fn cases(tokens: u64) -> impl Iterator<Item = Case> {
    LENGTHS.into_iter().flat_map(move |length| {
        [false, true].into_iter().flat_map(move |selected| {
            [ActivationPrecision::Bf16, ActivationPrecision::F32]
                .into_iter()
                .map(move |precision| Case {
                    length,
                    tokens: tokens.min(length),
                    selected,
                    precision,
                })
                .filter(Case::runs)
        })
    })
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_one_token_and_sequences_take_host_rows() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    for tokens in [1, 5] {
        for case in cases(tokens) {
            compare(&mut gpu, case);
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_split_attention_takes_host_rows() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_attention_sums(AttentionSums::Split);
    for tokens in [1, 5] {
        for case in cases(tokens) {
            let (_, split) = launches("split_attention", || attend_in(&mut gpu, case, host_upload));
            if !case.selected
                && case.precision == ActivationPrecision::Bf16
                && case.length - case.tokens >= 191
            {
                assert!(split > 0, "{case:?}: the split kernel did not run");
            }
            compare(&mut gpu, case);
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_the_fast_prompt_takes_host_rows() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    // The last one takes more than one pass over the scratch.
    let long = [false, true].map(|selected| Case {
        length: 1024,
        tokens: 530,
        selected,
        precision: ActivationPrecision::Bf16,
    });
    for case in cases(20).chain(long) {
        let before = gpu.fast_attention_engaged();
        compare(&mut gpu, case);
        if case.precision == ActivationPrecision::Bf16 {
            assert_eq!(gpu.fast_attention_engaged(), before + 2, "{case:?}");
        }
    }
}

const HEADS: u64 = 16;
const KV: u64 = 2;
const D: u64 = 256;
const ROW: u64 = KV * D;
const OUTPUT: u64 = HEADS * D * 4;

fn geometry(context: u64, precision: ActivationPrecision) -> GroupedAttentionGeometry {
    ok(GroupedAttentionGeometry::new(
        HEADS,
        KV,
        D,
        64,
        1e-6,
        1e7,
        context,
        precision,
        StoredDType::Bf16,
    ))
}

fn inputs(gpu: &mut RocmDeviceMemory, seed: u64) -> [RocmAllocation; 3] {
    let q = lcg(seed, (HEADS * 2 * D) as usize, 3.0);
    let k = lcg(seed + 1, ROW as usize, 3.0);
    let v = lcg(seed + 2, ROW as usize, 3.0);
    [q, k, v].map(|x| upload(gpu, &f32_bytes(&x)))
}

fn inputs_of(x: &[RocmAllocation; 3]) -> GroupedAttentionInputs<'_, RocmAllocation> {
    GroupedAttentionInputs {
        gated_query: view(&x[0], HEADS * 2 * D * 4),
        key: view(&x[1], ROW * 4),
        value: view(&x[2], ROW * 4),
    }
}

/// The bytes of rows `0..context` of one cache, different for every seed.
fn content(seed: u64, context: u64, precision: ActivationPrecision) -> Vec<u8> {
    stored(precision, &lcg(seed, (context * ROW) as usize, 1.0))
}

/// Two streams at different positions in one call: the outputs, then the caches.
fn streams(
    gpu: &mut RocmDeviceMemory,
    length: u64,
    precision: ActivationPrecision,
    make: Make,
) -> Vec<Vec<u8>> {
    let cache_bytes = length * ROW * precision.stored_bytes();
    let norm = upload(gpu, &bf16_bytes(&lcg(1, D as usize, 0.5)));
    let norms = GroupedAttentionNorms {
        query: view(&norm, D * 2),
        key: view(&norm, D * 2),
    };
    let tokens = [inputs(gpu, 100), inputs(gpu, 200)];
    let mut caches =
        [7, 8].map(|seed| [seed, seed + 10].map(|s| make(gpu, &content(s, length, precision))));
    let mut outs = [zeros(gpu, OUTPUT), zeros(gpu, OUTPUT)];
    let mut rows: Vec<_> = tokens
        .iter()
        .zip(&mut caches)
        .zip(&mut outs)
        .zip([length - 1, length / 2])
        .map(
            |(((x, [keys, values]), out), position)| GroupedAttentionRow {
                inputs: inputs_of(x),
                position,
                cache: GroupedAttentionCache {
                    keys: view_mut(keys, cache_bytes),
                    values: view_mut(values, cache_bytes),
                },
                output: view_mut(out, OUTPUT),
            },
        )
        .collect();
    ok(gpu.execute_grouped_attention_rows(&norms, geometry(length, precision), &mut rows));
    drop(rows);
    ok(gpu.wait());
    let mut all: Vec<_> = outs.iter().map(|out| gpu.read(out, OUTPUT)).collect();
    all.extend(caches.iter().flatten().map(|c| gpu.read(c, cache_bytes)));
    all
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_rows_of_streams_take_host_rows() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    for (arithmetic, sums) in [
        (LinearArithmetic::Precise, AttentionSums::Ordered),
        (LinearArithmetic::Precise, AttentionSums::Split),
        (LinearArithmetic::Fast, AttentionSums::Ordered),
    ] {
        gpu.set_linear_arithmetic(arithmetic);
        gpu.set_attention_sums(sums);
        for length in LENGTHS {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let card = streams(&mut gpu, length, precision, upload);
                let host = streams(&mut gpu, length, precision, host_upload);
                assert!(
                    card == host,
                    "{arithmetic:?} {sums:?} {length} {precision:?}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_the_indexer_append_takes_its_key_from_host_rows() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let g = ok(Qwen4IndexerGeometry::new(
        4,
        D,
        4,
        64,
        1e-6,
        1e7,
        4,
        ActivationPrecision::Bf16,
        StoredDType::Bf16,
    ));
    let norm = upload(&mut gpu, &bf16_bytes(&lcg(1, D as usize, 0.5)));
    let mut append = |entry: u32, make: Make| {
        let keys: Vec<_> = (0..4)
            .map(|r| make(&mut gpu, &f32_bytes(&lcg(10 + r, D as usize, 3.0))))
            .collect();
        let mut tail = zeros(&mut gpu, ok(g.tail_bytes()));
        let mut pooled = zeros(&mut gpu, ok(g.pooled_bytes()));
        let state = Qwen4IndexerKeys {
            tail: view_mut(&mut tail, ok(g.tail_bytes())),
            pooled: view_mut(&mut pooled, ok(g.pooled_bytes())),
        };
        let norm = view(&norm, D * 2);
        match entry {
            0 => ok(gpu.execute_qwen4_indexer_append(view(&keys[0], D * 4), norm, g, 3, state)),
            1 => {
                let mut row = [Qwen4IndexerAppendRow {
                    key: view(&keys[0], D * 4),
                    position: 3,
                    state,
                }];
                ok(gpu.execute_qwen4_indexer_append_rows(&norm, g, &mut row));
            }
            _ => {
                let keys: Vec<_> = keys.iter().map(|k| view(k, D * 4)).collect();
                ok(gpu.execute_qwen4_indexer_append_sequence(&norm, g, 0, &keys, state));
            }
        }
        ok(gpu.wait());
        [
            gpu.read(&tail, ok(g.tail_bytes())),
            gpu.read(&pooled, ok(g.pooled_bytes())),
        ]
    };
    for entry in 0..3 {
        assert!(
            append(entry, upload) == append(entry, host_upload),
            "{entry}"
        );
    }
}

/// The last position of the context over caches that exist on the card and in
/// host rows: no wait between a launch and the copy that follows it.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_copies_and_launches_see_each_others_rows() {
    const CONTEXT: u64 = 2048;
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
        let g = geometry(CONTEXT, precision);
        let length = CONTEXT * ROW * precision.stored_bytes();
        let norm = upload(&mut gpu, &bf16_bytes(&lcg(1, D as usize, 0.5)));
        let token = inputs(&mut gpu, 100);
        let zero = vec![0; length as usize];
        let mut card = [upload(&mut gpu, &zero), upload(&mut gpu, &zero)];
        let mut host = [host_upload(&mut gpu, &zero), host_upload(&mut gpu, &zero)];
        for round in 0..40_u64 {
            let new = [round, round + 1000].map(|seed| content(seed, CONTEXT, precision));
            let mut outs = Vec::new();
            for caches in [&mut card, &mut host] {
                for (cache, bytes) in caches.iter_mut().zip(&new) {
                    // The kernel of the round before has read the old rows of the host pair.
                    if round % 2 == 0 {
                        ok(gpu.populate_device_allocation_from_host(cache, 0, bytes));
                    } else {
                        ok(gpu.wait());
                        ok(gpu.populate_idle_allocation_from_host(cache, 0, bytes));
                        ok(gpu.order_launches_after_copies());
                    }
                }
                let mut out = zeros(&mut gpu, OUTPUT);
                let [keys, values] = caches;
                ok(gpu.execute_grouped_attention(
                    inputs_of(&token),
                    GroupedAttentionNorms {
                        query: view(&norm, D * 2),
                        key: view(&norm, D * 2),
                    },
                    g,
                    CONTEXT - 1,
                    GroupedAttentionCache {
                        keys: view_mut(keys, length),
                        values: view_mut(values, length),
                    },
                    view_mut(&mut out, OUTPUT),
                ));
                outs.push(out);
            }
            // The row the kernel has just written, copied out without a wait.
            for (on_card, in_host) in card.iter().zip(&host) {
                let mut copied = vec![0; length as usize];
                ok(gpu.copy_device_bytes_to_host(view(in_host, length), &mut copied));
                ok(gpu.wait());
                assert!(copied == gpu.read(on_card, length), "{precision:?} {round}");
                assert!(copied != new[0] && copied != new[1], "no row was written");
            }
            assert!(
                gpu.read(&outs[0], OUTPUT) == gpu.read(&outs[1], OUTPUT),
                "{precision:?} {round}: output"
            );
        }
    }
}
