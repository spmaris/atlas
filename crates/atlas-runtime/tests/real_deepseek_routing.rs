//! Required, bit for bit on the CPU reference and on ROCm: the router logits,
//! the selected ids and ranks, the unbiased scores and the final weights, all
//! against the oracle. Requires `ATLAS_DEEPSEEK_V4_ROOT`; never prints paths.
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared fixture"
)]
#[path = "support/latent_fixture.rs"]
mod fixture;
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

use std::collections::BTreeMap;
use std::time::Instant;

use atlas_backends::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    DeviceMemoryBackend, EmbeddingExecutionBackend, LinearExecutionBackend, ReferenceDeviceMemory,
    RouterScoreReadbackBackend,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, HashedRoutingPlan, ModelPlan, Operation,
    OperationKind, RoutingDecision, RoutingPlan, RoutingScore, RoutingWeightNormalization,
    ScoredRoutingPlan, StoredDType, TensorId, TensorRole, TensorSpec, TokenId, TokenPosition,
    WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerActionOutcome, TokenExecution,
};
use fixture::{ok, spec_of, ulp_distance};
use oracle::config::{ModelArgs, NumericsMode, OracleSettings};
use oracle::model::{self, ForwardOptions};
use oracle::ops;
use oracle::safetensors::{Checkpoint, TensorSpec as OracleTensor, write_safetensors};
use oracle::summary::StageValue;

const INPUT: &str = "test.router_input";
const EXPERT_BASE: u64 = 1000;

trait Readable: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError>;
}

impl Readable for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

#[cfg(feature = "rocm")]
impl Readable for atlas_backends::RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

trait Backend:
    Readable + EmbeddingExecutionBackend + LinearExecutionBackend + RouterScoreReadbackBackend
{
}

impl<T> Backend for T where
    T: Readable + EmbeddingExecutionBackend + LinearExecutionBackend + RouterScoreReadbackBackend
{
}

fn stage_values(output: &model::ForwardOutput, name: &str) -> Vec<f32> {
    match output.stage(name) {
        Some(stage) => match &stage.value {
            StageValue::Tensor { values, .. } => values.clone(),
            _ => panic!("stage {name} is not a tensor"),
        },
        None => panic!("the oracle produced no stage {name}"),
    }
}

fn dtype_name(dtype: StoredDType) -> &'static str {
    match dtype {
        StoredDType::F32 => "F32",
        StoredDType::Bf16 => "BF16",
        StoredDType::I64 => "I64",
        other => panic!("unexpected dtype {other:?} in a router group"),
    }
}

struct Scratch {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    router_bytes: u64,
}

struct LayerRouter {
    layer: usize,
    hashed: bool,
    weight_name: String,
    selection_name: String,
    plan: ModelPlan,
}

fn weight_name(layer: usize) -> String {
    format!("layers.{layer}.ffn.gate.weight")
}

fn scratch(
    real: &CheckpointIndex,
    router: &LayerRouter,
    input: &[f32],
    token: usize,
    experts: usize,
) -> Scratch {
    let dir = ok(tempfile::tempdir());
    let mut tensors = Vec::new();
    let mut router_bytes = 0;
    for name in [&router.weight_name, &router.selection_name] {
        let indexed = match real.tensor_by_name(name) {
            Some(v) => v,
            None => panic!("tensor {name} is missing from the checkpoint"),
        };
        let bytes = indexed.shape().iter().product::<u64>()
            * u64::from(indexed.dtype().bits_per_element())
            / 8;
        router_bytes += bytes;
        tensors.push(OracleTensor::new(
            name,
            dtype_name(indexed.dtype()),
            indexed.shape().iter().map(|d| *d as usize).collect(),
            ok(real.read_tensor_payload_exact(name, bytes))
                .bytes()
                .to_vec(),
        ));
    }
    let mut table = vec![0_f32; (token + 1) * input.len()];
    table[token * input.len()..].copy_from_slice(input);
    tensors.push(OracleTensor::new(
        INPUT,
        "F32",
        vec![token + 1, input.len()],
        fixture::f32_bytes(&table),
    ));
    for expert in 0..experts {
        for projection in 0..3 {
            tensors.push(OracleTensor::new(
                &format!("stand_in.expert.{expert}.{projection}"),
                "F32",
                vec![1, 1],
                0_f32.to_le_bytes().to_vec(),
            ));
        }
    }
    let path = dir.path().join("router.safetensors");
    ok(write_safetensors(&path, &tensors));
    Scratch {
        _dir: dir,
        path,
        router_bytes,
    }
}

fn router_plan(
    real: &CheckpointIndex,
    args: &ModelArgs,
    layer: usize,
    token: usize,
) -> LayerRouter {
    let hashed = layer < args.n_hash_layers;
    let weight_name = weight_name(layer);
    let selection_name = if hashed {
        format!("layers.{layer}.ffn.gate.tid2eid")
    } else {
        format!("layers.{layer}.ffn.gate.bias")
    };
    let experts = args.n_routed_experts;
    let mut tensors = Vec::new();
    let embedding = TensorSpec::new(
        TensorId::from_name(INPUT),
        INPUT,
        vec![token as u64 + 1, args.dim as u64],
        StoredDType::F32,
        None,
    );
    let weight = spec_of(real, &weight_name, None);
    let selection = spec_of(real, &selection_name, None);
    let mut groups = vec![
        WeightGroup::new(
            WeightGroupId::new(1),
            WeightGroupKind::Embedding,
            vec![WeightGroupMember::new(embedding.id(), TensorRole::Weight)],
        ),
        WeightGroup::new(
            WeightGroupId::new(2),
            WeightGroupKind::Router {
                layer: layer as u32,
            },
            vec![
                WeightGroupMember::new(weight.id(), TensorRole::Weight),
                WeightGroupMember::new(
                    selection.id(),
                    if hashed {
                        TensorRole::RouterHashTable
                    } else {
                        TensorRole::RouterSelectionBias
                    },
                ),
            ],
        ),
    ];
    tensors.push(embedding);
    tensors.push(weight);
    tensors.push(selection);
    let mut candidates = Vec::new();
    for expert in 0..experts {
        let mut members = Vec::new();
        for (projection, role) in [
            TensorRole::ExpertGateWeight,
            TensorRole::ExpertUpWeight,
            TensorRole::ExpertDownWeight,
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("stand_in.expert.{expert}.{projection}");
            let spec = TensorSpec::new(
                TensorId::from_name(&name),
                name,
                vec![1, 1],
                StoredDType::F32,
                None,
            );
            members.push(WeightGroupMember::new(spec.id(), role));
            tensors.push(spec);
        }
        let id = WeightGroupId::new(EXPERT_BASE + expert as u64);
        groups.push(WeightGroup::new(
            id,
            WeightGroupKind::Expert {
                layer: layer as u32,
                expert: expert as u32,
            },
            members,
        ));
        candidates.push(id);
    }
    let routing = if hashed {
        RoutingPlan::Hashed(ok(HashedRoutingPlan::new(
            args.dim as u64,
            candidates.clone(),
            args.n_activated_experts,
            args.vocab_size as u64,
            RoutingScore::SqrtSoftplus,
            RoutingWeightNormalization::Sum,
            args.route_scale,
        )))
    } else {
        RoutingPlan::Scored(ok(ScoredRoutingPlan::new(
            args.dim as u64,
            candidates.clone(),
            args.n_activated_experts,
            RoutingScore::SqrtSoftplus,
            true,
            RoutingWeightNormalization::Sum,
            args.route_scale,
        )))
    };
    let plan = ok(ModelPlan::new(
        "real-routing",
        tensors,
        groups,
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(1)]),
            Operation::with_routing(layer as u32, WeightGroupId::new(2), routing),
            Operation::with_routed_weights(
                OperationKind::SparseExperts {
                    layer: layer as u32,
                },
                Vec::new(),
                candidates,
                args.n_activated_experts,
            ),
        ],
    ));
    LayerRouter {
        layer,
        hashed,
        weight_name,
        selection_name,
        plan,
    }
}

fn context(token: u32) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6260),
        TokenId::new(u64::from(token)),
        TokenPosition::new(0),
    )
}

struct Picked {
    expert: usize,
    rank: usize,
    raw_score: f32,
    weight: f32,
}

struct RouteRun {
    picked: Vec<Picked>,
    microseconds: u128,
}

fn run_runtime<B: Backend>(
    scratch: &Scratch,
    router: &LayerRouter,
    token: u32,
    memory: B,
    plan: ModelPlan,
) -> RouteRun {
    let mut runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(
            scratch.path.clone(),
        ))),
        HostStoreCapacity::new(1 << 28),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 28),
            ActivationStoreCapacity::new(1 << 20),
        )),
        memory,
    ));
    let mut input: Option<ActivationId> = None;
    for action in ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(token),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(runtime.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let input = match input {
        Some(v) => v,
        None => panic!("the embedding produced no activation"),
    };
    let started = Instant::now();
    let mut execution = TokenExecution::new(context(token));
    let decision: RoutingDecision = ok(execution.route_and_prepare(&mut runtime, 1, 2, input));
    let microseconds = started.elapsed().as_micros();
    let summary = execution.finish();
    assert!(!summary.failed);
    assert_eq!(
        summary.score_readback_bytes,
        args_expert_bytes(&router.plan),
        "router score readback bytes"
    );
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    let picked = decision
        .selections()
        .map(|e| Picked {
            expert: (e.group().value() - EXPERT_BASE) as usize,
            rank: e.rank(),
            raw_score: e.raw_score(),
            weight: match e.normalized_weight() {
                Some(w) => w,
                None => panic!("scored and hashed routing always publish weights"),
            },
        })
        .collect();
    RouteRun {
        picked,
        microseconds,
    }
}

fn args_expert_bytes(plan: &ModelPlan) -> u64 {
    match plan.operations()[2].routed_weight_groups() {
        Some(r) => r.candidates().len() as u64 * 4,
        None => panic!("no routed candidates"),
    }
}

fn run_logits<B: Backend>(
    backend: &mut B,
    weight: &[u8],
    x: &[f32],
    rows: u64,
    columns: u64,
) -> Vec<f32> {
    let input = fixture::f32_bytes(x);
    let mut i = ok(backend.allocate_device_bytes(input.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut i, 0, &input));
    let mut w = ok(backend.allocate_device_bytes(weight.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut w, 0, weight));
    ok(backend.synchronize_device_transfers());
    let out_bytes = rows * 4;
    let mut o = ok(backend.allocate_device_bytes(out_bytes));
    ok(backend.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&i, 0, i.byte_len())),
        ok(DeviceAllocationView::new(&w, 0, w.byte_len())),
        columns,
        rows,
        StoredDType::Bf16,
        ok(DeviceAllocationViewMut::new(&mut o, 0, out_bytes)),
    ));
    ok(backend.synchronize_linear_execution());
    let out = ok(backend.read(&o, out_bytes));
    ok(backend.release_device_allocation(&mut o));
    ok(backend.release_device_allocation(&mut w));
    ok(backend.release_device_allocation(&mut i));
    fixture::f32_values(&out)
}

struct Reference {
    logits: Vec<f32>,
    ids: Vec<usize>,
    scores: Vec<f32>,
    weights: Vec<f32>,
}

fn diff_report(label: &str, name: &str, actual: &[f32], expected: &[f32]) -> usize {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let mut mismatches = 0;
    let mut max_ulp = 0;
    let mut max_abs = 0_f64;
    for (a, e) in actual.iter().zip(expected) {
        assert!(a.is_finite() && e.is_finite(), "{label} {name} not finite");
        if a.to_bits() != e.to_bits() {
            mismatches += 1;
        }
        max_ulp = max_ulp.max(ulp_distance(*a, *e));
        max_abs = max_abs.max((f64::from(*a) - f64::from(*e)).abs());
    }
    println!(
        "{label} {name}: values={} bit_mismatches={mismatches} max_abs={max_abs:e} max_ulp={max_ulp}",
        actual.len()
    );
    mismatches
}

fn check_decision(label: &str, run: &RouteRun, reference: &Reference) {
    assert_eq!(run.picked.len(), reference.ids.len(), "{label} count");
    let mut mismatches = 0;
    for (rank, picked) in run.picked.iter().enumerate() {
        assert_eq!(picked.rank, rank, "{label} rank");
        if picked.expert != reference.ids[rank] {
            mismatches += 1;
        }
        let id = reference.ids[rank];
        if picked.raw_score.to_bits() != reference.scores[id].to_bits() {
            mismatches += 1;
        }
        if picked.weight.to_bits() != reference.weights[rank].to_bits() {
            mismatches += 1;
        }
    }
    println!(
        "{label} decision: ids={:?} oracle_ids={:?} bit_mismatches={mismatches}",
        run.picked.iter().map(|p| p.expert).collect::<Vec<_>>(),
        reference.ids
    );
    assert_eq!(
        mismatches, 0,
        "{label}: ids, ranks, scores or weights differ"
    );
}

fn check_real_routing(numerics: NumericsMode) {
    let settings = match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(value) => value,
        Err(error) => panic!("oracle configuration error: {error}"),
    };
    let oracle_started = Instant::now();
    let oracle_checkpoint = ok(Checkpoint::open(&settings.root));
    let args: ModelArgs = ok(model::load_model_args(&oracle_checkpoint));
    let layers = [0_usize, 3, 42];
    assert!(args.n_hash_layers > 0 && args.n_hash_layers <= 3);
    assert!(layers.iter().all(|l| *l < args.n_layers));
    let forward = ok(model::forward(
        &oracle_checkpoint,
        &args,
        &ForwardOptions {
            token: settings.token,
            position: 0,
            layers: layers[2] + 1,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    println!(
        "real_routing token={} hidden={} experts={} top_k={} hash_layers={} vocabulary={} route_scale={} oracle_us={}",
        settings.token,
        args.dim,
        args.n_routed_experts,
        args.n_activated_experts,
        args.n_hash_layers,
        args.vocab_size,
        args.route_scale,
        oracle_started.elapsed().as_micros()
    );

    let real_index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        settings.root.join("model.safetensors.index.json"),
    )));
    #[cfg(feature = "rocm")]
    let device = {
        use atlas_backends::{
            BackendKind, DeviceDiscovery, DeviceId, DeviceSelection, RocmBackend, select_device,
        };
        let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
            Ok(value) => ok(value.parse::<u32>()),
            Err(_) => 0,
        };
        let device = ok(select_device(
            &ok(RocmBackend::new().enumerate_devices()),
            DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
        ));
        println!(
            "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
            device.id(),
            device.name(),
            device.architecture().unwrap_or("unknown")
        );
        device
    };

    for layer in layers {
        let x = stage_values(&forward, &format!("layer_{layer}_ffn_norm"));
        assert_eq!(x.len(), args.dim);
        let ids = match forward.routing_ids(layer) {
            Some(v) => v.to_vec(),
            None => panic!("the oracle produced no routing stage for layer {layer}"),
        };
        let scores = match forward.routing_scores(layer) {
            Some(v) => v.to_vec(),
            None => panic!("no oracle scores"),
        };
        let weights = match forward.routing_weights(layer) {
            Some(v) => v.to_vec(),
            None => panic!("no oracle weights"),
        };
        let gate_name = weight_name(layer);
        let gate_bytes = args.n_routed_experts * args.dim * 2;
        let gate_f32: Vec<f32> = ok(oracle_checkpoint.read(&gate_name, 0, gate_bytes))
            .chunks_exact(2)
            .map(|c| oracle::formats::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        let logits = ok(ops::matvec_dense(
            &x,
            &gate_f32,
            args.n_routed_experts,
            args.dim,
        ));
        let reference = Reference {
            logits,
            ids,
            scores,
            weights,
        };
        // The oracle's scores are a function of its logits: tie the two stages.
        for (logit, score) in reference.logits.iter().zip(&reference.scores) {
            assert_eq!(ops::sqrt_softplus(*logit).to_bits(), score.to_bits());
        }

        let router = router_plan(&real_index, &args, layer, settings.token as usize);
        let scratch = scratch(
            &real_index,
            &router,
            &x,
            settings.token as usize,
            args.n_routed_experts,
        );
        println!(
            "layer {layer}: kind={} selection_tensor={} router_bytes_read={} oracle_ids={:?}",
            if router.hashed {
                "hashed(tid2eid)"
            } else {
                "scored(bias)"
            },
            router.selection_name.rsplit('.').next().unwrap_or(""),
            scratch.router_bytes,
            reference.ids
        );
        let weight_payload = ok(real_index.read_tensor_payload_exact(
            &router.weight_name,
            (args.n_routed_experts * args.dim * 2) as u64,
        ))
        .bytes()
        .to_vec();

        let cpu_logits = run_logits(
            &mut ReferenceDeviceMemory::with_reported_capacity(1 << 28),
            &weight_payload,
            &x,
            args.n_routed_experts as u64,
            args.dim as u64,
        );
        let cpu_started = Instant::now();
        let cpu = run_runtime(
            &scratch,
            &router,
            settings.token,
            ReferenceDeviceMemory::with_reported_capacity(1 << 31),
            router_plan(&real_index, &args, layer, settings.token as usize).plan,
        );
        println!(
            "layer {layer}: cpu_route_us={} cpu_total_us={}",
            cpu.microseconds,
            cpu_started.elapsed().as_micros()
        );
        let label = format!("layer {layer} cpu_vs_oracle");
        assert_eq!(
            diff_report(&label, "router_logits", &cpu_logits, &reference.logits),
            0,
            "{label} logits must be bit-exact"
        );
        check_decision(&label, &cpu, &reference);

        #[cfg(feature = "rocm")]
        {
            use atlas_backends::RocmDeviceMemory;
            let gpu_logits = run_logits(
                &mut ok(RocmDeviceMemory::open(device.clone())),
                &weight_payload,
                &x,
                args.n_routed_experts as u64,
                args.dim as u64,
            );
            let gpu_started = Instant::now();
            let gpu = run_runtime(
                &scratch,
                &router,
                settings.token,
                ok(RocmDeviceMemory::open(device.clone())),
                router_plan(&real_index, &args, layer, settings.token as usize).plan,
            );
            println!(
                "layer {layer}: rocm_route_us={} rocm_total_us={} (includes staging and transfers; not a kernel benchmark)",
                gpu.microseconds,
                gpu_started.elapsed().as_micros()
            );
            let label = format!("layer {layer} rocm_vs_oracle");
            assert_eq!(
                diff_report(&label, "router_logits", &gpu_logits, &reference.logits),
                0,
                "{label} logits must be bit-exact"
            );
            diff_report(
                &format!("layer {layer} rocm_vs_cpu"),
                "router_logits",
                &gpu_logits,
                &cpu_logits,
            );
            check_decision(&label, &gpu, &reference);
        }
        let _ = router.layer;
    }
    #[cfg(not(feature = "rocm"))]
    println!("rocm feature disabled: CPU-vs-oracle check only");
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_3_42_routing_matches_oracle_on_cpu_and_rocm() {
    check_real_routing(NumericsMode::F32);
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_3_42_routing_matches_the_upstream_qat_oracle_on_cpu_and_rocm() {
    check_real_routing(NumericsMode::UpstreamQat);
}
