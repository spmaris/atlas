//! Whole prompts of the tiny models: experts multiplied once for many rows
//! give the tokens and logits of experts multiplied row by row.

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_testkit::ok;

use super::*;
use crate::runtime::weight_eviction::kept_tests::{
    Tiny, bytes_beside_experts, expert_use, experts_on_device, tight_stores,
};
use crate::{GenerationRequest, StageSynchronization, WeightEvictionPolicy};

pub(super) type Rt = Runtime<ReferenceDeviceMemory>;
pub(super) type Steps = Vec<(TokenId, Option<u64>)>;

pub(super) const AMPLE: u64 = 1 << 26;
pub(super) const DEFERRED: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

fn try_answer(runtime: &mut Rt, length: u64) -> Result<Steps, RuntimeError> {
    try_generate(runtime, length, 3)
}

fn try_generate(runtime: &mut Rt, length: u64, tokens: u64) -> Result<Steps, RuntimeError> {
    let prompt = (0..length)
        .map(|at| TokenId::new((at * 7 + at / 5 + 3) % 16))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(3), prompt, tokens);
    let outcome = match runtime.generate(request.with_logits_digests(true)) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().retiring_bytes(), 0);
    let steps = outcome.steps().iter();
    Ok(steps
        .map(|step| (step.selected_token(), step.logits_digest()))
        .collect())
}

pub(super) fn answer(runtime: &mut Rt, length: u64) -> Steps {
    ok(try_answer(runtime, length))
}

fn open(tiny: &Tiny, activations: u64, lanes: usize) -> Rt {
    let policy = WeightEvictionPolicy::DecayedFrequency;
    tiny.open_with([AMPLE, AMPLE], activations, policy)
        .with_prompt_lanes(lanes)
        .with_grouped_prompt_rows(2)
}

/// `open` with every row's experts by themselves.
fn open_today(tiny: &Tiny, activations: u64, lanes: usize) -> Rt {
    open(tiny, activations, lanes).with_grouped_prompt_rows(usize::MAX)
}

#[test]
fn grouped_rows_give_the_results_of_single_rows() {
    for tiny in Tiny::all() {
        for length in [5, 30, 80] {
            let mut single = open(&tiny, 1 << 24, 1);
            let expected = answer(&mut single, length);
            assert!(single.stage_sync.grouped_slices.is_empty());
            let expected_use = expert_use(&single);
            for synchronization in [StageSynchronization::PerStage, DEFERRED] {
                for lanes in [2, 7, 64, 128] {
                    let runtime = open(&tiny, 1 << 24, lanes);
                    let mut runtime = runtime.with_stage_synchronization(synchronization);
                    let name = tiny.name();
                    let steps = answer(&mut runtime, length);
                    assert_eq!(steps, expected, "{name}: {length} tokens, {lanes} together");
                    assert_eq!(
                        expert_use(&runtime),
                        expected_use,
                        "{name}: {lanes} together"
                    );
                    let most = runtime.stage_sync.grouped_slices.iter().max();
                    // The last prompt token runs by itself.
                    let rows = lanes.min(length as usize - 1);
                    assert_eq!(most, Some(&rows), "{name}: {length} tokens");
                }
            }
        }
    }
}

/// Chunks on each side of the switch as it is set by default, and a grouped
/// chunk followed by a short one whose rows run by themselves.
#[test]
fn only_chunks_of_enough_rows_are_grouped() {
    const FROM: usize = crate::runtime::forward::GROUPED_PROMPT_ROWS;
    let policy = WeightEvictionPolicy::DecayedFrequency;
    for tiny in Tiny::all() {
        // The last prompt token is no part of a chunk.
        for (rows, lanes, grouped) in [
            (FROM - 1, 512, None),
            (FROM, 512, Some(FROM)),
            (FROM + 2 + 9, FROM + 2, Some(FROM + 2)),
        ] {
            let name = format!("{}: {rows} rows, {lanes} together", tiny.name());
            let length = rows as u64 + 1;
            let expected = answer(&mut open(&tiny, 1 << 24, 1), length);
            let runtime = tiny.open_with([AMPLE, AMPLE], 1 << 24, policy);
            let mut runtime = runtime.with_prompt_lanes(lanes);
            assert_eq!(answer(&mut runtime, length), expected, "{name}");
            let slices = &runtime.stage_sync.grouped_slices;
            assert_eq!(slices.is_empty(), grouped.is_none(), "{name}");
            assert!(slices.iter().all(|&rows| Some(rows) == grouped), "{name}");
            let ordered = runtime.stage_sync.ordered_reads;
            // Once per row and layer and once per slice.
            let most = grouped.map_or(0, |rows| (rows + 1) * slices.len());
            assert_eq!(ordered, most, "{name}");
        }
    }
}

/// A grouped chunk, a short chunk whose rows run by themselves and the decode,
/// while experts leave the device and those that stayed launch early, give the
/// results of ample stores without groups and without early launches.
#[test]
fn grouped_and_single_chunks_and_decode_agree_with_evictions_and_early_launches() {
    const LANES: usize = crate::runtime::forward::GROUPED_PROMPT_ROWS + 2;
    const LENGTH: u64 = LANES as u64 + 9 + 1;
    for tiny in Tiny::all() {
        for policy in [
            WeightEvictionPolicy::LeastRecentlyUsed,
            WeightEvictionPolicy::DecayedFrequency,
        ] {
            let name = format!("{}, {policy:?}", tiny.name());
            let ample = tiny.open_with([AMPLE, AMPLE], 1 << 24, policy);
            let mut ample = ample
                .with_prompt_lanes(LANES)
                .with_grouped_prompt_rows(usize::MAX);
            let expected = answer(&mut ample, LENGTH);
            assert!(ample.stage_sync.grouped_slices.is_empty(), "{name}");
            assert!(ample.stage_sync.early_stages.is_empty(), "{name}");
            let layers = ample.plan().operations().iter();
            let layers = layers.filter(|one| one.routed_weight_groups().is_some());
            let layers = layers.count();

            let small = tight_stores(&tiny, bytes_beside_experts(&ample));
            let run = |tokens: u64| {
                let runtime = tiny.open_with(small, 1 << 24, policy);
                let mut runtime = runtime
                    .with_prompt_lanes(LANES)
                    .with_stage_synchronization(DEFERRED);
                let steps = ok(try_generate(&mut runtime, LENGTH, tokens));
                assert_eq!(steps, expected[..tokens as usize], "{name}");
                assert!(experts_on_device(&runtime) < experts_on_device(&ample));
                let slices = &runtime.stage_sync.grouped_slices;
                assert!(!slices.is_empty(), "{name}");
                assert!(slices.iter().all(|&rows| rows == LANES), "{name}");
                runtime.stage_sync.early_stages.len()
            };
            let (first, all) = (run(1), run(3));
            // The last prompt token walks by itself: what is above one stage a
            // layer launched early in the short chunk.
            assert!(first > layers, "{name}: {first} early, {layers} layers");
            assert!(all > first, "{name}: no early launch in the decode");
        }
    }
}

/// A store that shortens a chunk below the switch leaves its rows by themselves.
#[test]
fn a_chunk_counts_the_rows_that_joined() {
    const ROWS: usize = 16;
    let tiny = &Tiny::all()[0];
    let expected = answer(&mut open(tiny, 1 << 24, 1), ROWS as u64 + 1);
    let mut shortened = 0;
    for step in 0..40 {
        let runtime = open(tiny, (1 << 13) + step * 1024, ROWS);
        let mut runtime = runtime.with_grouped_prompt_rows(ROWS);
        match try_answer(&mut runtime, ROWS as u64 + 1) {
            Ok(steps) => assert_eq!(steps, expected),
            Err(_) => continue,
        }
        let rows = &runtime.stage_sync;
        shortened += usize::from(rows.grouped_slices.is_empty() && rows.ordered_reads > 0);
    }
    assert!(
        shortened > 0,
        "no store shortened a chunk that began grouped"
    );
}

/// Every store that is large enough for rows by themselves is large enough
/// with groups; single rows, slices and whole groups all occur and all agree.
#[test]
fn a_small_activation_store_makes_slices_or_single_rows() {
    const TOGETHER: usize = 16;
    const LENGTH: u64 = 18;
    // The other needs of V4.1 are so large that no store leaves its experts
    // room for a single row only.
    let mut single = 0;
    for tiny in Tiny::all() {
        let expected = answer(&mut open(&tiny, 1 << 24, 1), LENGTH);
        let (mut sliced, mut whole) = (0, 0);
        let mut bytes = 1 << 13;
        while bytes < 1 << 21 {
            bytes += bytes / 5;
            let mut today = open_today(&tiny, bytes, TOGETHER);
            if try_answer(&mut today, LENGTH).is_err() {
                continue;
            }
            let mut runtime = open(&tiny, bytes, TOGETHER);
            let steps = answer(&mut runtime, LENGTH);
            assert_eq!(steps, expected, "{}: {bytes} bytes", tiny.name());
            match runtime.stage_sync.grouped_slices.iter().max() {
                None => single += 1,
                Some(&TOGETHER) => whole += 1,
                Some(_) => sliced += 1,
            }
        }
        assert!(
            sliced > 0 && whole > 0,
            "{}: {sliced} sliced, {whole} whole",
            tiny.name()
        );
    }
    assert!(single > 0);
}

/// In steps from the smallest store that serves rows by themselves to one that
/// takes a whole group at once: the rows and the outputs that wait for them
/// leave a walking row half the store, and that is enough for it.
#[test]
fn no_store_size_that_serves_single_rows_fails_grouped_ones() {
    const TOGETHER: usize = 8;
    const LENGTH: u64 = 9;
    for tiny in Tiny::all() {
        let name = tiny.name();
        // A row of V4.1 needs so much that few sizes lie below a whole group.
        let step = if matches!(tiny, Tiny::V41(_)) {
            128
        } else {
            512
        };
        let (mut served, mut grouped, mut whole) = (0, 0, false);
        for bytes in (1_u64 << 11..1 << 17).step_by(step) {
            let mut today = open_today(&tiny, bytes, TOGETHER);
            if try_answer(&mut today, LENGTH).is_err() {
                continue;
            }
            served += 1;
            let mut runtime = open(&tiny, bytes, TOGETHER);
            match try_answer(&mut runtime, LENGTH) {
                Ok(_) => {}
                // The very smallest store: a walking row alone needs more than
                // half of it, and the other rows' outputs take what is over.
                Err(_) if served == 1 => {}
                Err(error) => panic!("{name}, {bytes} bytes: {error:?}"),
            }
            assert!(!runtime.stage_sync.grouped_over_half, "{name}, {bytes}");
            let slices = &runtime.stage_sync.grouped_slices;
            grouped += usize::from(!slices.is_empty());
            whole = slices.contains(&TOGETHER);
            if whole {
                break;
            }
        }
        assert!(
            whole && grouped > 2,
            "{name}: {grouped} of {served} grouped"
        );
    }
}
