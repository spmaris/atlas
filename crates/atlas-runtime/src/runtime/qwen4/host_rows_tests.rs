//! A parked conversation does not depend on where its rows were: the same bytes
//! from either place, and it returns into the other.

use std::path::Path;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_qwen4_checkpoint};

use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, WeightEvictionPolicy,
};

const BIG: u64 = 1 << 24;
const ROWS: u64 = 64;

type Rt = Runtime<ReferenceDeviceMemory>;

/// The tiny model with two attention layers.
fn checkpoint() -> tempfile::TempDir {
    let mut json = tiny_config_json();
    json["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    let directory = ok(tempfile::tempdir());
    ok(write_qwen4_checkpoint(directory.path(), &json));
    directory
}

fn runtime(root: &Path, layers: u64) -> Rt {
    let config: Qwen4Config = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(BIG),
        ActivationStoreCapacity::new(0),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
    let memory = ReferenceDeviceMemory::with_reported_capacity(4 * BIG);
    let rt = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(BIG),
        capacity,
        memory,
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
    .with_sequence_reuse(ROWS)
    .with_conversation_parking(Some(1 << 30));
    ok(rt.with_host_attention_layers(layers))
}

fn prompt(seed: u64, length: usize) -> Vec<u64> {
    (0..length as u64)
        .map(|at| (seed * 7 + at * 5 + 3) % 15)
        .collect()
}

fn generate(rt: &mut Rt, ids: &[u64]) -> GenerationOutcome {
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        ids.iter().map(|id| TokenId::new(*id)).collect(),
        4,
    )
    .with_logits_digests(true);
    ok(rt.generate(request))
}

/// A runtime that has parked the first conversation for a second one.
fn parked(root: &Path, layers: u64) -> Rt {
    let mut rt = runtime(root, layers);
    generate(&mut rt, &prompt(1, 33));
    generate(&mut rt, &prompt(2, 17));
    assert_eq!(rt.parked_conversation_tokens(), [36]);
    rt
}

fn bytes(rt: &Rt) -> &[u8] {
    let parking = rt.retained.parking.as_ref().expect("parking");
    &parking.parked[0].bytes
}

#[test]
fn the_parked_bytes_are_the_same_from_either_place() {
    let directory = checkpoint();
    let device = parked(directory.path(), 0);
    for layers in [1, 2] {
        let host = parked(directory.path(), layers);
        assert!(bytes(&device) == bytes(&host), "{layers} layers");
    }
}

/// Both ways of going on: after every token read, and from the mark, where
/// another reply than the parked one follows the first prompt.
#[test]
fn a_conversation_returns_into_rows_in_the_other_place() {
    let directory = checkpoint();
    let first = prompt(1, 33);
    let mut alone = runtime(directory.path(), 0);
    let reply = generate(&mut alone, &first);
    let mut whole = first.clone();
    whole.extend(reply.tokens().iter().map(|token| token.value()));
    whole.extend([2, 9]);
    let marked = [&first[..], &[(reply.tokens()[0].value() + 1) % 15, 8]].concat();
    for longer in [whole, marked] {
        let mut alone = runtime(directory.path(), 0);
        generate(&mut alone, &first);
        let want = generate(&mut alone, &longer);
        assert!(want.reused_prompt_tokens() > 0);
        for (from, to) in [(0, 2), (2, 0), (1, 2), (2, 1)] {
            let mut rt = parked(directory.path(), from);
            // The live conversation goes without the parked one, which frees
            // the runtime for another number of layers.
            let held = rt.retained.held.take().expect("a live conversation");
            ok(rt.release_held(held));
            let mut rt = ok(rt.with_host_attention_layers(to));
            let got = generate(&mut rt, &longer);
            assert_eq!(
                got.reused_prompt_tokens(),
                want.reused_prompt_tokens(),
                "{from} to {to}"
            );
            assert_eq!(got.tokens(), want.tokens(), "{from} to {to}");
            for (a, b) in got.steps().iter().zip(want.steps()) {
                assert_eq!(a.logits_digest(), b.logits_digest(), "{from} to {to}");
            }
        }
    }
}
