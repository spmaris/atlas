//! The routed experts grouped by expert over many rows (the large scratch of
//! `execute_routed_experts_rows`) against the same call without it: every
//! activation and output bit, at row counts around the switch-over and at the
//! most rows, over routing that spreads, piles onto the same experts, leaves
//! every group a single slot, gives experts the slot counts around the group
//! sizes, reaches the group bound, and mixes all group sizes.

use super::qwen4_moe_rows::{Allocation, Stored, packed, packed_views};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

const CANDIDATES: usize = 256;
const INTER: u64 = 512;
/// Slots per expert on both sides of the group sizes 8, 4, 2 and 1.
const SLOT_COUNTS: [usize; 8] = [7, 8, 9, 15, 16, 17, 23, 31];
/// 7 slots for every expert at top 16: the most groups for those slots, and as
/// many as the group bound allows.
const BOUND_ROWS: usize = 112;
/// The narrowest width the wide kernels take, and the model's.
const HIDDEN: [u64; 2] = [512, 2048];

/// Router logits of `rows` tokens with `top_k` experts each.
fn routings(rows: usize, top_k: usize) -> Vec<(&'static str, Vec<f32>)> {
    let noise = lcg(7 + rows as u64, rows * CANDIDATES, 1.0);
    // The experts `pick(row, e)` win, with uneven weights.
    let favoured = |pick: &dyn Fn(usize, usize) -> usize| {
        let mut logits: Vec<f32> = noise.iter().map(|v| v / 8.0).collect();
        for r in 0..rows {
            for e in 0..top_k {
                let at = r * CANDIDATES + pick(r, e) % CANDIDATES;
                logits[at] = 6.0 + noise[at];
            }
        }
        logits
    };
    vec![
        ("random", noise.clone()),
        ("same experts in every row", favoured(&|_, e| 17 * e + 3)),
        // No expert repeats while rows * top_k <= CANDIDATES; `BOUND_ROWS`
        // rows of top 16 give every expert 7 slots.
        ("single-slot groups", favoured(&|r, e| r * top_k + e)),
        // While rows >= 31, experts 0..top_k.min(8) get exactly `SLOT_COUNTS`
        // slots; the others share the rest.
        (
            "slot counts around the group sizes",
            favoured(&|r, e| {
                if e < SLOT_COUNTS.len() && r < SLOT_COUNTS[e] {
                    e
                } else {
                    100 + (r * top_k + e) % 150
                }
            }),
        ),
        // Expert 0 takes every row, the others between one and a few.
        (
            "one hot expert",
            favoured(&|r, e| {
                if e == 0 {
                    0
                } else {
                    1 + (r * 7 + e * 29) % 200
                }
            }),
        ),
    ]
}

struct Run {
    activations: Vec<Vec<u32>>,
    outputs: Vec<Vec<u32>>,
}

#[allow(clippy::too_many_arguments, reason = "the operands of one call")]
fn run(
    gpu: &mut RocmDeviceMemory,
    table: &PackedExpertTable<Allocation>,
    hidden: u64,
    logits: &[f32],
    top_k: usize,
    xs: &[Allocation],
    precision: ActivationPrecision,
    large: bool,
) -> Run {
    let rows = xs.len();
    let scores = upload(gpu, &f32_bytes(logits));
    let mut selection = zeros(gpu, (rows * top_k * 8) as u64);
    let activation_bytes = top_k as u64 * INTER * 4;
    let mut activations: Vec<_> = (0..rows).map(|_| zeros(gpu, activation_bytes)).collect();
    let mut outputs: Vec<_> = (0..rows).map(|_| zeros(gpu, hidden * 4)).collect();
    let bytes = ok(large_routed_scratch_bytes(top_k, hidden, rows).ok_or("scratch size"));
    // Filled with non-zero bytes: nothing may be read before it is written.
    let mut scratch = upload(gpu, &vec![0xA5; bytes as usize]);
    let _count = expert_launch_count();
    let before = gpu.large_experts_engaged();
    {
        let inputs: Vec<_> = xs.iter().map(|x| view(x, hidden * 4)).collect();
        let mut av: Vec<_> = activations
            .iter_mut()
            .map(|a| view_mut(a, activation_bytes))
            .collect();
        let mut ov: Vec<_> = outputs
            .iter_mut()
            .map(|y| view_mut(y, hidden * 4))
            .collect();
        ok(gpu.execute_routed_experts_rows(
            view(&scores, logits.len() as u64 * 4),
            table,
            top_k,
            &inputs,
            hidden,
            INTER,
            precision,
            view_mut(&mut selection, (rows * top_k * 8) as u64),
            &mut av,
            &mut ov,
            large.then(|| view_mut(&mut scratch, bytes)),
        ));
    }
    ok(gpu.wait());
    assert_eq!(
        gpu.large_experts_engaged() - before,
        u64::from(large),
        "which kernels ran"
    );
    let bits = |gpu: &mut RocmDeviceMemory, a: &Allocation, n: u64| -> Vec<u32> {
        read_f32(gpu, a, n as usize)
            .iter()
            .map(|v| v.to_bits())
            .collect()
    };
    let result = Run {
        activations: activations
            .iter()
            .map(|a| bits(gpu, a, top_k as u64 * INTER))
            .collect(),
        outputs: outputs.iter().map(|y| bits(gpu, y, hidden)).collect(),
    };
    for mut a in [scores, selection, scratch]
        .into_iter()
        .chain(activations)
        .chain(outputs)
    {
        ok(gpu.release_device_allocation(&mut a));
    }
    result
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_large_routed_experts_match_the_rows_kernels() {
    let mut gpu = open_gpu();
    for hidden in HIDDEN {
        compare(&mut gpu, hidden);
    }
}

/// A row's bits must not depend on the rows that share its launch.
#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_routed_experts_rows_equal_each_row_alone() {
    let mut gpu = open_gpu();
    let (hidden, top_k) = (2048, 8);
    let experts = stored_experts(&mut gpu, hidden);
    let views = expert_views(&experts);
    let mut table =
        ok(ok(gpu.packed_expert_table(&views, hidden, INTER, top_k)).ok_or("no expert table"));
    let xs: Vec<_> = (0..33)
        .map(|r| {
            let values = lcg(900 + r as u64, hidden as usize, 1.0);
            upload(&mut gpu, &f32_bytes(&values))
        })
        .collect();
    let bf16 = ActivationPrecision::Bf16;
    for (name, logits) in routings(xs.len(), top_k) {
        let alone: Vec<Run> = xs
            .chunks(1)
            .zip(logits.chunks(CANDIDATES))
            .map(|(x, own)| run(&mut gpu, &table, hidden, own, top_k, x, bf16, false))
            .collect();
        for rows in [2, 16, 17, 31, 32, 33] {
            let own = &logits[..rows * CANDIDATES];
            let xs = &xs[..rows];
            let together = run(&mut gpu, &table, hidden, own, top_k, xs, bf16, false);
            for (r, one) in alone.iter().take(rows).enumerate() {
                let same = one.outputs[0] == together.outputs[r]
                    && one.activations[0] == together.activations[r];
                assert!(same, "{name}: row {r} of {rows} differs from the row alone");
            }
        }
    }
    for mut x in xs {
        ok(gpu.release_device_allocation(&mut x));
    }
    ok(gpu.release_device_allocation(&mut table.allocation));
}

fn stored_experts(gpu: &mut RocmDeviceMemory, hidden: u64) -> Vec<[[Stored; 3]; 2]> {
    (0..CANDIDATES as u64)
        .map(|e| {
            [
                packed(gpu, 1000 + 10 * e, 2 * INTER, hidden),
                packed(gpu, 1005 + 10 * e, hidden, INTER),
            ]
        })
        .collect()
}

fn expert_views(experts: &[[[Stored; 3]; 2]]) -> Vec<PackedExpertViews<'_, Allocation>> {
    experts
        .iter()
        .map(|[gate_up, down]| PackedExpertViews {
            gate_up: packed_views(gate_up),
            down: packed_views(down),
        })
        .collect()
}

fn compare(gpu: &mut RocmDeviceMemory, hidden: u64) {
    let experts = stored_experts(gpu, hidden);
    let views = expert_views(&experts);
    let mut compared = 0;
    for top_k in [1, 8, 16] {
        let mut table =
            ok(ok(gpu.packed_expert_table(&views, hidden, INTER, top_k)).ok_or("no expert table"));
        for rows in [
            1,
            9,
            // Around the 32 rows of one launch of the rows kernels.
            17,
            31,
            32,
            33,
            48,
            LARGE_ROUTED_ROWS - 1,
            LARGE_ROUTED_ROWS,
            65,
            BOUND_ROWS,
            512,
        ] {
            if rows == 512 && top_k == 1 {
                continue;
            }
            let xs: Vec<_> = (0..rows)
                .map(|r| upload(gpu, &f32_bytes(&lcg(500 + r as u64, hidden as usize, 1.0))))
                .collect();
            for (name, logits) in routings(rows, top_k) {
                for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                    let old = run(gpu, &table, hidden, &logits, top_k, &xs, precision, false);
                    let new = run(gpu, &table, hidden, &logits, top_k, &xs, precision, true);
                    let at = format!("{name}: rows {rows} top_k {top_k} {precision:?}");
                    assert!(
                        old.outputs.iter().flatten().any(|v| *v != 0),
                        "{at}: all zero"
                    );
                    for (r, (a, b)) in old.activations.iter().zip(&new.activations).enumerate() {
                        assert!(a == b, "{at}: activations of row {r} differ");
                    }
                    for (r, (a, b)) in old.outputs.iter().zip(&new.outputs).enumerate() {
                        let off = a.iter().zip(b).filter(|(a, b)| a != b).count();
                        assert!(off == 0, "{at}: {off} outputs of row {r} differ");
                    }
                    compared += 1;
                }
            }
            for mut x in xs {
                ok(gpu.release_device_allocation(&mut x));
            }
        }
        ok(gpu.release_device_allocation(&mut table.allocation));
    }
    println!("{compared} large calls matched the rows kernels at hidden {hidden}");
}
