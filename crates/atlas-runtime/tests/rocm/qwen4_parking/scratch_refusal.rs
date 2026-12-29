//! A prompt the fast attention has no scratch for fails, and leaves the runtime
//! as good as new (ignored: needs ROCm).

use std::error::Error;

use atlas_backend::{BackendError, DeviceMemoryOperation};
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{LinearArithmetic, Summation};
use atlas_runtime::{GenerationRequest, Runtime};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_qwen4_checkpoint};

use super::super::qwen4_reuse::runtime_with_kv;
use super::cases::{Conversation, Turn, assert_same, request};

/// Rows of the runtimes that keep sequences.
const REUSE: u64 = 64;
/// New tokens that make a request's state larger than one step of the scratch.
const LONG: u64 = 4100;

/// The tiny model with attention heads of the width the fast kernels serve.
fn checkpoint() -> tempfile::TempDir {
    let directory = ok(tempfile::tempdir());
    let mut json = tiny_config_json();
    json["text_config"]["head_dim"] = serde_json::json!(256);
    // The rotary width stays 4, within the indexer's heads.
    json["text_config"]["rope_parameters"]["partial_rotary_factor"] = serde_json::json!(0.015625);
    ok(write_qwen4_checkpoint(directory.path(), &json));
    directory
}

fn fast(directory: &tempfile::TempDir) -> Runtime<RocmDeviceMemory> {
    runtime_with_kv(directory.path(), Summation::Sequential, 1 << 28)
        .with_linear_arithmetic(LinearArithmetic::Fast)
}

fn prompt(seed: u64, length: u64) -> Vec<u64> {
    (0..length).map(|at| (seed + at * 5) % 15).collect()
}

/// Runs `request` with the next `fails` made to fail; the error must be that of
/// the scratch, and no fast attention may have run.
fn refuse(
    rt: &mut Runtime<RocmDeviceMemory>,
    request: GenerationRequest,
    fails: DeviceMemoryOperation,
) {
    let before = rt.device_memory().fast_attention_engaged();
    rt.device_memory().fail_next_fast_attention_scratch(fails);
    let Err(error) = rt.generate(request) else {
        panic!("generated without the scratch");
    };
    let mut cause: Option<&dyn Error> = Some(&error);
    let found = loop {
        match cause {
            Some(one) => match one.downcast_ref::<BackendError>() {
                Some(BackendError::PromptAttentionCopy { operation, .. }) => break *operation,
                _ => cause = one.source(),
            },
            None => panic!("another failure: {error:?}"),
        }
    };
    assert_eq!(found, fails);
    // A process-wide counter: run these tests on one thread.
    assert_eq!(rt.device_memory().fast_attention_engaged(), before);
}

/// The outcome equals a fresh runtime's, and the fast attention ran for it.
fn serves_as_new(rt: &mut Runtime<RocmDeviceMemory>, directory: &tempfile::TempDir) {
    let before = rt.device_memory().fast_attention_engaged();
    let got = ok(rt.generate(request(&prompt(2, 12), 4)));
    assert!(rt.device_memory().fast_attention_engaged() > before);
    let want = ok(fast(directory).generate(request(&prompt(2, 12), 4)));
    assert_same(&got, &want);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_prompt_without_the_scratch_fails_and_the_next_is_unchanged() {
    let directory = checkpoint();
    let mut rt = fast(&directory);
    refuse(
        &mut rt,
        request(&prompt(1, 12), 4),
        DeviceMemoryOperation::Allocate,
    );
    assert_eq!(rt.device_memory().held_fast_attention_scratch_bytes(), 0);
    serves_as_new(&mut rt, &directory);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_larger_context_without_the_scratch_fails_and_the_next_is_unchanged() {
    let directory = checkpoint();
    let mut rt = fast(&directory);
    serves_as_new(&mut rt, &directory);
    let small = rt.device_memory().held_fast_attention_scratch_bytes();
    assert!(small > 0);
    // The smaller scratch is given back first; a free that does not run keeps it.
    refuse(
        &mut rt,
        request(&prompt(1, 12), LONG),
        DeviceMemoryOperation::Release,
    );
    assert_eq!(
        rt.device_memory().held_fast_attention_scratch_bytes(),
        small
    );
    serves_as_new(&mut rt, &directory);
    refuse(
        &mut rt,
        request(&prompt(1, 12), LONG),
        DeviceMemoryOperation::Allocate,
    );
    assert_eq!(rt.device_memory().held_fast_attention_scratch_bytes(), 0);
    serves_as_new(&mut rt, &directory);
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_parked_conversation_returns_after_a_prompt_without_the_scratch() {
    let directory = checkpoint();
    let mut shared = fast(&directory)
        .with_sequence_reuse(REUSE)
        .with_conversation_parking(Some(1 << 30));
    let talk = |seed| {
        let alone = fast(&directory).with_sequence_reuse(REUSE);
        Conversation::new(alone, seed, 12, 15, 4)
    };
    let (mut first, mut second) = (talk(1), talk(2));
    first.check(&mut shared);
    second.check(&mut shared);
    assert_eq!(shared.parked_conversation_tokens().len(), 1);
    refuse(
        &mut shared,
        request(&prompt(3, 12), LONG),
        DeviceMemoryOperation::Allocate,
    );
    // Both are parked now, the failed request's state is gone.
    assert_eq!(shared.parked_conversation_tokens().len(), 2);
    first.follow(Turn::Extend(2));
    let (reused, alone) = first.check(&mut shared);
    assert!(reused > 0);
    assert_eq!(reused, alone);
}
