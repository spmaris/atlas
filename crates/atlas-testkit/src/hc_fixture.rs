//! Synthetic two-stream hyper-connection model, built test-locally from the
//! canonical synthetic MoE plan: every `Attention` is wrapped in
//! `StreamMix(attn) .. StreamCombine(attn)` and every `Residual` becomes
//! `StreamCombine(ffn)` after a `StreamMix(ffn)` placed before `Routing`; a
//! `StreamCollapse` precedes the final normalization.
//!
//! `Attention(DensePrefix)` keeps its own norm and residual add here: inside the
//! hyper-connection it is simply an opaque sublayer `f(x)` of the mixed row.

use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ModelPlan, Operation, OperationKind, StoredDType, TensorId, TensorRole, TensorSpec,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};

use crate::ok;

pub const HC_STREAMS: u32 = 2;
pub const HC_ITERATIONS: u32 = 20;
pub const HC_NORM_EPS: f32 = 1e-6;
pub const HC_EPS: f32 = 1e-6;
pub const HC_SITE_NORM_EPS: f32 = 1e-5;

fn hc_values(seed: u64, count: usize, amplitude: f32) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            (unit * 2.0 - 1.0) * amplitude
        })
        .collect()
}

pub fn hc_tensor_declarations(layers: u32, hidden: u64) -> Vec<(String, Vec<u64>, Vec<f32>)> {
    let streams = u64::from(HC_STREAMS);
    let mix = (streams + 2) * streams;
    let flat = streams * hidden;
    let mut list = Vec::new();
    for layer in 0..u64::from(layers) {
        for (site_index, site) in ["attn", "ffn"].into_iter().enumerate() {
            let seed = layer * 10 + site_index as u64;
            list.push((
                format!("layers.{layer}.hc_{site}_fn"),
                vec![mix, flat],
                hc_values(100 + seed, (mix * flat) as usize, 0.25),
            ));
            list.push((
                format!("layers.{layer}.hc_{site}_base"),
                vec![mix],
                hc_values(200 + seed, mix as usize, 0.4),
            ));
            list.push((
                format!("layers.{layer}.hc_{site}_scale"),
                vec![3],
                vec![0.8 + 0.05 * seed as f32, 0.9, 1.1],
            ));
            list.push((
                format!("layers.{layer}.hc_{site}_norm.weight"),
                vec![hidden],
                (0..hidden)
                    .map(|i| 1.0 + 0.03 * (i as f32) + 0.01 * seed as f32)
                    .collect(),
            ));
        }
    }
    list.push((
        "hc_head_fn".to_owned(),
        vec![streams, flat],
        hc_values(300, (streams * flat) as usize, 0.25),
    ));
    list.push((
        "hc_head_base".to_owned(),
        vec![streams],
        hc_values(301, streams as usize, 0.4),
    ));
    list.push(("hc_head_scale".to_owned(), vec![1], vec![0.7]));
    list
}

pub fn build_hc_checkpoint(
    config: &SyntheticMoeConfig,
) -> (
    tempfile::TempDir,
    CheckpointIndex,
    std::collections::BTreeMap<String, Vec<f32>>,
) {
    let dir = ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut weights = std::collections::BTreeMap::new();
    let mut entries: Vec<(String, Vec<u64>, Vec<f32>)> =
        crate::forward_fixture::synthetic_tensor_declarations(config)
            .into_iter()
            .map(|(name, shape)| {
                let values = crate::forward_fixture::synthetic_tensor_values(&name, &shape);
                (name, shape, values)
            })
            .collect();
    entries.extend(hc_tensor_declarations(
        config.layers(),
        u64::from(config.hidden_size()),
    ));
    for (name, shape, values) in entries {
        let start = payload.len();
        for value in &values {
            payload.extend_from_slice(&value.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, payload.len()]
            }),
        );
        weights.insert(name, values);
    }
    let header_bytes = ok(serde_json::to_vec(&header));
    let mut file_bytes = (header_bytes.len() as u64).to_le_bytes().to_vec();
    file_bytes.extend_from_slice(&header_bytes);
    file_bytes.extend_from_slice(&payload);
    let path = dir.path().join("synthetic-hc.safetensors");
    ok(std::fs::write(&path, file_bytes));
    let index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (dir, index, weights)
}

fn hc_tensor_spec(name: &str, shape: &[u64]) -> TensorSpec {
    TensorSpec::new(
        TensorId::from_name(name),
        name,
        shape.to_vec(),
        StoredDType::F32,
        None,
    )
}

pub fn build_hc_plan(config: &SyntheticMoeConfig, checkpoint: &CheckpointIndex) -> ModelPlan {
    use atlas_core::{
        HyperConnectionPlan, HyperConnectionSite, ResidualStreams, StreamCollapsePlan,
    };
    let base = ok(SyntheticMoeAdapter.build_plan(config, checkpoint));
    let hidden = u64::from(config.hidden_size());
    let streams = u64::from(HC_STREAMS);
    let mix = (streams + 2) * streams;
    let flat = streams * hidden;
    let mut tensors: Vec<TensorSpec> = base.tensors().cloned().collect();
    let mut groups: Vec<WeightGroup> = base.weight_groups().cloned().collect();
    let mut next_group = groups.iter().map(|g| g.id().value()).max().unwrap_or(0) + 1;
    let mut site_groups = std::collections::BTreeMap::new();
    let plan = ok(HyperConnectionPlan::new(
        HC_STREAMS,
        hidden,
        HC_ITERATIONS,
        HC_NORM_EPS,
        HC_EPS,
        HC_SITE_NORM_EPS,
    ));
    for layer in 0..config.layers() {
        for (site, label) in [
            (HyperConnectionSite::Attention, "attn"),
            (HyperConnectionSite::FeedForward, "ffn"),
        ] {
            let members = [
                (
                    format!("layers.{layer}.hc_{label}_fn"),
                    vec![mix, flat],
                    TensorRole::Weight,
                ),
                (
                    format!("layers.{layer}.hc_{label}_base"),
                    vec![mix],
                    TensorRole::Auxiliary,
                ),
                (
                    format!("layers.{layer}.hc_{label}_scale"),
                    vec![3],
                    TensorRole::Auxiliary,
                ),
                (
                    format!("layers.{layer}.hc_{label}_norm.weight"),
                    vec![hidden],
                    TensorRole::Normalization,
                ),
            ];
            let mut group_members = Vec::new();
            for (name, shape, role) in members {
                let spec = hc_tensor_spec(&name, &shape);
                group_members.push(WeightGroupMember::new(spec.id(), role));
                tensors.push(spec);
            }
            let id = WeightGroupId::new(next_group);
            next_group += 1;
            groups.push(WeightGroup::new(
                id,
                WeightGroupKind::HyperConnection { layer, site },
                group_members,
            ));
            site_groups.insert((layer, site), id);
        }
    }
    let mut head_members = Vec::new();
    for (name, shape, role) in [
        ("hc_head_fn", vec![streams, flat], TensorRole::Weight),
        ("hc_head_base", vec![streams], TensorRole::Auxiliary),
        ("hc_head_scale", vec![1], TensorRole::Auxiliary),
    ] {
        let spec = hc_tensor_spec(name, &shape);
        head_members.push(WeightGroupMember::new(spec.id(), role));
        tensors.push(spec);
    }
    let head_group = WeightGroupId::new(next_group);
    groups.push(WeightGroup::new(
        head_group,
        WeightGroupKind::StreamCollapse,
        head_members,
    ));
    let collapse = ok(StreamCollapsePlan::new(
        HC_STREAMS,
        hidden,
        HC_NORM_EPS,
        HC_EPS,
    ));
    let mut operations = Vec::new();
    for operation in base.operations() {
        match operation.kind().clone() {
            OperationKind::Attention { layer } => {
                let site = HyperConnectionSite::Attention;
                operations.push(Operation::with_stream_mix(
                    layer,
                    site,
                    site_groups[&(layer, site)],
                    plan,
                ));
                operations.push(operation.clone());
                operations.push(Operation::with_stream_combine(layer, site, plan));
            }
            OperationKind::Routing { layer } => {
                let site = HyperConnectionSite::FeedForward;
                operations.push(Operation::with_stream_mix(
                    layer,
                    site,
                    site_groups[&(layer, site)],
                    plan,
                ));
                operations.push(operation.clone());
            }
            OperationKind::Residual { layer } => {
                operations.push(Operation::with_stream_combine(
                    layer,
                    HyperConnectionSite::FeedForward,
                    plan,
                ));
            }
            OperationKind::FinalNormalization => {
                operations.push(Operation::with_stream_collapse(head_group, collapse));
                operations.push(operation.clone());
            }
            _ => operations.push(operation.clone()),
        }
    }
    let plan = ok(ModelPlan::new(
        "synthetic-hyper-connection",
        tensors,
        groups,
        operations,
    ));
    plan.with_residual_streams(ok(ResidualStreams::new(HC_STREAMS)))
}
