//! The synthetic model with its experts stored as slices of fused
//! `[experts, hidden, hidden]` tensors must generate exactly what the same
//! model stored one tensor per projection generates, at any tier capacity.

use std::{collections::BTreeMap, fs};

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ExecutionTraceId, ModelPlan, StoredDType, TensorId, TensorSpec, TokenId, TokenPosition,
    WeightGroup, WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationOutcome, GenerationRequest,
    HostStoreCapacity, KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, WeightEvictionPolicy,
};
use atlas_testkit::forward_fixture::*;
use atlas_testkit::ok;

const STEPS: u64 = 6;
const PROJECTIONS: [&str; 3] = ["gate", "up", "down"];

fn fused_name(layer: u32, projection: &str) -> String {
    format!("layers.{layer}.experts.{projection}_fused.weight")
}

/// A checkpoint holding every tensor of `weights` except the per-expert ones,
/// plus per layer and projection one tensor stacking the experts.
fn fused_checkpoint(
    config: &SyntheticMoeConfig,
    weights: &BTreeMap<String, Vec<f32>>,
    dir: &std::path::Path,
) -> CheckpointIndex {
    let hidden = u64::from(config.hidden_size());
    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    for (name, shape) in synthetic_tensor_declarations(config) {
        if !name.contains(".experts.") {
            tensors.push((name.clone(), shape, weights[&name].clone()));
        }
    }
    for layer in 0..config.layers() {
        for projection in PROJECTIONS {
            let mut values = Vec::new();
            for expert in 0..config.experts() {
                values.extend_from_slice(
                    &weights[&format!("layers.{layer}.experts.{expert}.{projection}.weight")],
                );
            }
            tensors.push((
                fused_name(layer, projection),
                vec![u64::from(config.experts()), hidden, hidden],
                values,
            ));
        }
    }
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, shape, values) in tensors {
        let start = payload.len();
        for value in values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name,
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, payload.len()]
            }),
        );
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&payload);
    let path = dir.join("fused.safetensors");
    ok(fs::write(&path, file));
    ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)))
}

/// The unfused plan with each expert group re-pointed at slices of the fused
/// tensors; every other group, tensor and operation is carried over.
fn fused_plan(
    config: &SyntheticMoeConfig,
    unfused: &ModelPlan,
    fused: &CheckpointIndex,
) -> ModelPlan {
    let hidden = u64::from(config.hidden_size());
    let mut tensors: Vec<TensorSpec> = unfused
        .tensors()
        .filter(|tensor| !tensor.name().contains(".experts."))
        .cloned()
        .collect();
    for layer in 0..config.layers() {
        for projection in PROJECTIONS {
            let name = fused_name(layer, projection);
            let indexed = ok(fused.tensor_by_name(&name).ok_or("missing fused tensor"));
            assert_eq!(
                indexed.shape(),
                [u64::from(config.experts()), hidden, hidden]
            );
            tensors.push(TensorSpec::new(
                TensorId::from_name(&name),
                name,
                indexed.shape().to_vec(),
                StoredDType::F32,
                None,
            ));
        }
    }
    let groups: Vec<WeightGroup> = unfused
        .weight_groups()
        .map(|group| match group.kind() {
            WeightGroupKind::Expert { layer, expert } => {
                let members = group
                    .members()
                    .map(|member| {
                        let name = ok(unfused.tensor(member.tensor()).ok_or("unknown tensor"))
                            .name()
                            .to_owned();
                        let projection = ok(PROJECTIONS
                            .iter()
                            .find(|projection| name.contains(&format!(".{projection}.")))
                            .ok_or("unknown projection"));
                        WeightGroupMember::slice(
                            TensorId::from_name(&fused_name(*layer, projection)),
                            member.role(),
                            u64::from(*expert),
                        )
                    })
                    .collect();
                WeightGroup::new(group.id(), group.kind().clone(), members)
            }
            _ => group.clone(),
        })
        .collect();
    ok(ModelPlan::new_with_exclusions(
        unfused.name(),
        tensors,
        groups,
        unfused.operations().to_vec(),
        Vec::new(),
    ))
}

struct Run {
    outcome: GenerationOutcome,
    device_evictions: u64,
    host_evictions: u64,
    device_resident: u64,
    host_resident: u64,
    non_routed_bytes: u64,
    largest_expert: u64,
    largest_required: u64,
}

const TOP_K: u64 = 2;

fn generate(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    host: u64,
    device: u64,
    policy: WeightEvictionPolicy,
) -> Run {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(device),
        ActivationStoreCapacity::new(1 << 20),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)));
    let groups: Vec<_> = plan
        .weight_groups()
        .map(|group| {
            (
                group.id(),
                matches!(group.kind(), WeightGroupKind::Expert { .. }),
            )
        })
        .collect();
    let mut runtime: Runtime<ReferenceDeviceMemory> = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(host),
        capacity,
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ));
    runtime = runtime.with_weight_eviction(policy);
    let outcome = ok(runtime.generate(
        GenerationRequest::new(
            ExecutionTraceId::new(8801),
            TokenId::new(3),
            TokenPosition::new(0),
            STEPS,
        )
        .with_logits_digests(true),
    ));
    let (mut device_evictions, mut host_evictions) = (0, 0);
    for step in outcome.steps() {
        device_evictions += step.summary().device_evictions;
        host_evictions += step.summary().host_evictions;
    }
    let bytes = |routed: bool| -> Vec<u64> {
        groups
            .iter()
            .filter(|(_, expert)| *expert == routed)
            .map(|(id, _)| {
                runtime
                    .device_store()
                    .group(*id)
                    .map_or(0, |group| group.allocation_bytes())
            })
            .collect()
    };
    let device_resident = runtime.device_store().resident_bytes();
    Run {
        outcome,
        device_evictions,
        host_evictions,
        device_resident,
        host_resident: runtime.host_store().resident_bytes(),
        non_routed_bytes: bytes(false).iter().sum(),
        largest_expert: bytes(true).into_iter().max().unwrap_or(0),
        largest_required: bytes(false).into_iter().max().unwrap_or(0),
    }
}

fn assert_same(fused: &Run, unfused: &Run) {
    assert_eq!(fused.outcome.tokens(), unfused.outcome.tokens());
    for (a, b) in fused.outcome.steps().iter().zip(unfused.outcome.steps()) {
        assert_eq!(a.selected_logit().to_bits(), b.selected_logit().to_bits());
        assert_eq!(a.logits_digest(), b.logits_digest());
    }
}

struct Models {
    fused: (ModelPlan, CheckpointIndex),
    unfused: (ModelPlan, CheckpointIndex),
}

fn models() -> (tempfile::TempDir, impl Fn() -> Models) {
    let config = SyntheticMoeConfig::tiny();
    let (dir, _, weights) = build_synthetic_checkpoint(&config);
    let path = dir.path().to_owned();
    let build = move || {
        let unfused_index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(
            path.join("synthetic.safetensors"),
        )));
        let unfused_plan = ok(SyntheticMoeAdapter.build_plan(&config, &unfused_index));
        let fused_index = fused_checkpoint(&config, &weights, &path);
        let plan = fused_plan(&config, &unfused_plan, &fused_index);
        Models {
            fused: (plan, fused_index),
            unfused: (unfused_plan, unfused_index),
        }
    };
    (dir, build)
}

#[test]
fn sliced_experts_generate_what_the_unfused_checkpoint_generates() {
    let (_dir, build) = models();
    let (m1, m2) = (build(), build());
    let fused = generate(
        m1.fused.0,
        m1.fused.1,
        1 << 20,
        1 << 20,
        WeightEvictionPolicy::Refuse,
    );
    let unfused = generate(
        m2.unfused.0,
        m2.unfused.1,
        1 << 20,
        1 << 20,
        WeightEvictionPolicy::Refuse,
    );
    assert_same(&fused, &unfused);
    assert_eq!((fused.device_evictions, fused.host_evictions), (0, 0));
    assert_eq!(fused.largest_expert, unfused.largest_expert);
}

#[test]
fn sliced_experts_survive_eviction_and_reload_under_tight_capacity() {
    let (_dir, build) = models();
    let (m1, m2, m3) = (build(), build(), build());
    let ample = generate(
        m1.unfused.0,
        m1.unfused.1,
        1 << 20,
        1 << 20,
        WeightEvictionPolicy::Refuse,
    );
    let device = ample.non_routed_bytes + TOP_K * ample.largest_expert;
    let host = TOP_K * ample.largest_expert + ample.largest_required;
    assert!(device < ample.device_resident);
    let unfused = generate(
        m2.unfused.0,
        m2.unfused.1,
        host,
        device,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    let fused = generate(
        m3.fused.0,
        m3.fused.1,
        host,
        device,
        WeightEvictionPolicy::LeastRecentlyUsed,
    );
    assert_same(&fused, &ample);
    assert_same(&fused, &unfused);
    assert!(fused.device_evictions > 0 && fused.host_evictions > 0);
    assert_eq!(fused.device_evictions, unfused.device_evictions);
    assert_eq!(fused.host_evictions, unfused.host_evictions);
    assert!(fused.device_resident <= device && fused.host_resident <= host);
}
