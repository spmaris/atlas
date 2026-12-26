//! The Qwen4 buffer pool on the CPU backend: bounded, and no stale reads.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::Summation;
use atlas_testkit::{ok, qwen4_fixture::tiny_config_json};

use super::qwen4_pool_cases::{
    a_kept_sequence_keeps_one_size_per_use, streams_keep_one_size_per_use,
};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

/// A runtime with every expert resident, as the CLI runs packs, or without.
fn make(f: &Fixture, resident: bool, summation: Summation, chunk: u64) -> impl Fn() -> Rt + '_ {
    move || {
        let runtime = runtime(&f.root, BIG, ReferenceFaultPlan::new()).0;
        let mut runtime = ok(runtime.with_summation(summation)).with_prompt_chunk(chunk);
        if resident {
            ok(runtime.preload_required_weights());
            ok(runtime.preload_routed_weights());
        }
        runtime
    }
}

fn each(check: impl Fn(&dyn Fn() -> Rt)) {
    let (plain, packed) = (fixture(&tiny_config_json()), packed_fixture());
    for summation in [Summation::Sequential, Summation::Parallel] {
        for chunk in [8, 512] {
            // The parallel order exists for packs only.
            if summation == Summation::Sequential {
                check(&make(&plain, false, summation, chunk));
            }
            check(&make(&packed, true, summation, chunk));
        }
    }
}

#[test]
fn a_stream_set_s_pool_keeps_one_size_per_use() {
    each(|make| streams_keep_one_size_per_use(make));
}

#[test]
fn a_kept_sequence_s_pool_keeps_one_size_per_use() {
    each(|make| a_kept_sequence_keeps_one_size_per_use(make));
}
