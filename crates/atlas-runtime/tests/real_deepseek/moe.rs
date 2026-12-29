//! The plan's candidates are the
//! selected experts in ascending expert id, so a candidate ordinal order is the
//! oracle's expert id order. The decision handed to the experts keeps the oracle
//! ranks and weights; its `raw_score` is a descending placeholder, because a plan
//! without a router operation validates dense evidence (descending scores) while a
//! biased or hashed router ranks by something else. Normalized weights never read it.
//! The CPU reference must match bit for
//! bit. On ROCm the only expected difference is the GPU `expf` inside SiLU; a stage
//! that is not bit-identical is held to the repository tolerance
//! `1e-5 * (1 + |reference|)`. Requires `ATLAS_DEEPSEEK_V4_ROOT`; never prints paths.
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;
use std::time::Instant;

use atlas_backend::{
    BackendError, BlockScaledFp8Geometry, BlockScaledFp8LinearBackend, DeviceAllocation,
    DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend, EmbeddingExecutionBackend,
    LinearExecutionBackend, MultiplyExecutionBackend, PackedF4ExecutionBackend,
    ResidualExecutionBackend, ScaleExecutionBackend, SiluExecutionBackend,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, ExpertPlan, ExpertSelection,
    HashedRoutingPlan, ModelPlan, Operation, OperationKind, RoutingDecision, RoutingScore,
    RoutingWeightNormalization, ScoredRoutingPlan, StoredDType, TensorId, TensorRole, TensorSpec,
    TokenId, TokenPosition, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, ExpertMeasurements, HostStoreCapacity,
    OperationInput, Runtime, RuntimeDeviceCapacity, SchedulerAction, SchedulerActionOutcome,
};
use fixture::{f32_bytes, f32_values, ok, ulp_distance};
use oracle::config::{ModelArgs, NumericsMode, OracleSettings};
use oracle::model::{self, ForwardOptions};
use oracle::safetensors::{Checkpoint, TensorSpec as OracleTensor, write_safetensors};
use oracle::summary::StageValue;

const INPUT: &str = "test.moe_input";
fn qat_policy() -> atlas_core::QuantizedInputPolicy {
    atlas_core::QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(
        atlas_core::DynamicBlockFp8Ue8m0Policy::new(128, 64, atlas_core::OutputRounding::Bf16),
    ))
}

const STAND_IN_BASE: u64 = 1000;

trait Backend:
    DeviceMemoryBackend
    + EmbeddingExecutionBackend
    + LinearExecutionBackend
    + BlockScaledFp8LinearBackend
    + PackedF4ExecutionBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
    + ResidualExecutionBackend
    + atlas_backend::ActivationQuantizationExecutionBackend
    + atlas_backend::Bf16RoundingExecutionBackend
    + atlas_backend::CompressorPoolExecutionBackend
    + atlas_backend::DeviceCopyExecutionBackend
    + atlas_backend::OverlappedCompressorPoolExecutionBackend
    + atlas_backend::HadamardFp4ExecutionBackend
    + atlas_backend::IndexerScoreExecutionBackend
    + atlas_backend::RowAccumulationExecutionBackend
    + atlas_backend::RowGatherExecutionBackend
    + atlas_backend::GatedDeltaNetExecutionBackend
    + atlas_backend::GroupedAttentionExecutionBackend
    + atlas_backend::LowRankHyperConnectionExecutionBackend
    + atlas_backend::NgramEmbeddingExecutionBackend
    + atlas_backend::RoundedElementwiseExecutionBackend
    + atlas_backend::SequentialLinearExecutionBackend
    + atlas_backend::SequentialLinearGroupBackend
    + atlas_backend::GluLinearGatedAddBackend
    + atlas_backend::BlockScaledE2m1LinearBackend
    + atlas_backend::PackedRoutedExpertsBackend
    + atlas_backend::HostRowsBackend
    + atlas_backend::Qwen4RowsBackend
    + atlas_backend::AsyncF32ReadbackBackend
    + atlas_backend::BoundedF32ReadbackBackend
    + atlas_backend::ModelBackend
{
    fn read(&self, a: &Self::Allocation, offset: u64, length: u64)
    -> Result<Vec<u8>, BackendError>;
}

impl Backend for ReferenceDeviceMemory {
    fn read(
        &self,
        a: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, offset, length)
    }
}

#[cfg(feature = "rocm")]
impl Backend for atlas_backend_rocm::RocmDeviceMemory {
    fn read(
        &self,
        a: &Self::Allocation,
        offset: u64,
        length: u64,
    ) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, offset, length)
    }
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
        StoredDType::I8 => "I8",
        StoredDType::I64 => "I64",
        StoredDType::F8E4M3 => "F8_E4M3",
        StoredDType::F8E8M0 => "F8_E8M0",
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn context(token: u32) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6270),
        TokenId::new(u64::from(token)),
        TokenPosition::new(0),
    )
}

fn payload(index: &CheckpointIndex, name: &str) -> (Vec<u8>, StoredDType, Vec<u64>) {
    let indexed = match index.tensor_by_name(name) {
        Some(v) => v,
        None => panic!("tensor {name} is missing from the checkpoint"),
    };
    let bytes =
        indexed.shape().iter().product::<u64>() * u64::from(indexed.dtype().bits_per_element()) / 8;
    (
        ok(index.read_tensor_payload_exact(name, bytes))
            .bytes()
            .to_vec(),
        indexed.dtype(),
        indexed.shape().to_vec(),
    )
}

fn run_logits<B: Backend>(backend: &mut B, weight: &[u8], x: &[f32], rows: u64) -> Vec<f32> {
    let columns = x.len() as u64;
    let input = f32_bytes(x);
    let mut i = ok(backend.allocate_device_bytes(input.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut i, 0, &input));
    let mut w = ok(backend.allocate_device_bytes(weight.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut w, 0, weight));
    ok(backend.wait());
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
    ok(backend.wait());
    let out = ok(backend.read(&o, 0, out_bytes));
    ok(backend.release_device_allocation(&mut o));
    ok(backend.release_device_allocation(&mut w));
    ok(backend.release_device_allocation(&mut i));
    f32_values(&out)
}

struct Picked {
    expert: usize,
    rank: usize,
    weight: f32,
}

fn route<B: Backend>(
    backend: &mut B,
    index: &CheckpointIndex,
    args: &ModelArgs,
    layer: usize,
    token: u32,
    x: &[f32],
) -> Vec<Picked> {
    let experts = args.n_routed_experts;
    let candidates: Vec<WeightGroupId> = (0..experts)
        .map(|e| WeightGroupId::new(STAND_IN_BASE + e as u64))
        .collect();
    let (gate, _, _) = payload(index, &format!("layers.{layer}.ffn.gate.weight"));
    let logits = run_logits(backend, &gate, x, experts as u64);
    let decision = if layer < args.n_hash_layers {
        let plan = ok(HashedRoutingPlan::new(
            args.dim as u64,
            candidates,
            args.n_activated_experts,
            args.vocab_size as u64,
            RoutingScore::SqrtSoftplus,
            RoutingWeightNormalization::Sum,
            args.route_scale,
        ));
        let (table, dtype, _) = payload(index, &format!("layers.{layer}.ffn.gate.tid2eid"));
        assert_eq!(dtype, StoredDType::I64);
        let width = args.n_activated_experts * 8;
        let row: Vec<i64> = table[token as usize * width..(token as usize + 1) * width]
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        ok(RoutingDecision::from_hashed(
            &plan,
            TokenId::new(u64::from(token)),
            &logits,
            &row,
        ))
    } else {
        let plan = ok(ScoredRoutingPlan::new(
            args.dim as u64,
            candidates,
            args.n_activated_experts,
            RoutingScore::SqrtSoftplus,
            true,
            RoutingWeightNormalization::Sum,
            args.route_scale,
        ));
        let (bias, dtype, _) = payload(index, &format!("layers.{layer}.ffn.gate.bias"));
        assert_eq!(dtype, StoredDType::F32);
        ok(RoutingDecision::from_scored(
            &plan,
            &logits,
            Some(&f32_values(&bias)),
        ))
    };
    decision
        .selections()
        .map(|s| Picked {
            expert: (s.group().value() - STAND_IN_BASE) as usize,
            rank: s.rank(),
            weight: match s.normalized_weight() {
                Some(w) => w,
                None => panic!("scored and hashed routing always publish weights"),
            },
        })
        .collect()
}

struct Moe {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    tensors: Vec<TensorSpec>,
    weight_groups: Vec<WeightGroup>,
    operations: Vec<Operation>,
    groups: BTreeMap<usize, WeightGroupId>,
    shared_group: WeightGroupId,
    checkpoint_bytes: u64,
}

impl Moe {
    fn plan(&self) -> ModelPlan {
        ok(ModelPlan::new(
            "real-moe",
            self.tensors.clone(),
            self.weight_groups.clone(),
            self.operations.clone(),
        ))
    }
}

fn build_moe(
    real: &CheckpointIndex,
    production: &ModelPlan,
    layer: usize,
    selected: &[usize],
    input: &[f32],
    token: usize,
) -> Moe {
    let dir = ok(tempfile::tempdir());
    let mut tensors: Vec<TensorSpec> = Vec::new();
    let mut files: Vec<OracleTensor> = Vec::new();
    let mut checkpoint_bytes = 0;
    let mut groups = Vec::new();
    let mut by_expert = BTreeMap::new();

    let embedding = TensorSpec::new(
        TensorId::from_name(INPUT),
        INPUT,
        vec![token as u64 + 1, input.len() as u64],
        StoredDType::F32,
        None,
    );
    let mut table = vec![0_f32; (token + 1) * input.len()];
    table[token * input.len()..].copy_from_slice(input);
    files.push(OracleTensor::new(
        INPUT,
        "F32",
        vec![token + 1, input.len()],
        f32_bytes(&table),
    ));
    groups.push(WeightGroup::new(
        WeightGroupId::new(1),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding.id(), TensorRole::Weight)],
    ));
    tensors.push(embedding);

    let mut bind = |kind: WeightGroupKind, id: WeightGroupId| {
        let source = match production.weight_groups().find(|g| g.kind() == &kind) {
            Some(v) => v,
            None => panic!("the production plan has no group {kind:?}"),
        };
        let mut members = Vec::new();
        for member in source.members() {
            let spec = match production.tensor(member.tensor()) {
                Some(v) => v.clone(),
                None => panic!("the production plan has no tensor of {kind:?}"),
            };
            let (bytes, dtype, shape) = payload(real, spec.name());
            checkpoint_bytes += bytes.len() as u64;
            files.push(OracleTensor::new(
                spec.name(),
                dtype_name(dtype),
                shape.iter().map(|d| *d as usize).collect(),
                bytes,
            ));
            members.push(WeightGroupMember::new(spec.id(), member.role()));
            tensors.push(spec);
        }
        groups.push(WeightGroup::new(id, kind, members));
    };
    // Ascending expert id: the candidate ordinal order is the oracle's order.
    let mut ascending = selected.to_vec();
    ascending.sort_unstable();
    let mut candidates = Vec::new();
    for (position, expert) in ascending.iter().enumerate() {
        let id = WeightGroupId::new(100 + position as u64);
        bind(
            WeightGroupKind::Expert {
                layer: layer as u32,
                expert: *expert as u32,
            },
            id,
        );
        by_expert.insert(*expert, id);
        candidates.push(id);
    }
    let shared_group = WeightGroupId::new(2);
    bind(
        WeightGroupKind::SharedExpert {
            layer: layer as u32,
        },
        shared_group,
    );

    let expert_plan: ExpertPlan = match production
        .operations()
        .iter()
        .find(|o| {
            o.kind()
                == &OperationKind::SparseExperts {
                    layer: layer as u32,
                }
        })
        .and_then(Operation::expert_execution)
    {
        Some(v) => v.with_shared_group(shared_group),
        None => panic!("the production plan has no expert plan for layer {layer}"),
    };
    let operations = vec![
        Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(1)]),
        Operation::with_routed_weights(
            OperationKind::SparseExperts {
                layer: layer as u32,
            },
            vec![shared_group],
            candidates,
            selected.len(),
        )
        .with_expert_execution(expert_plan),
    ];
    ok(ModelPlan::new(
        "real-moe",
        tensors.clone(),
        groups.clone(),
        operations.clone(),
    ));
    let path = dir.path().join("moe.safetensors");
    ok(write_safetensors(&path, &files));
    Moe {
        _dir: dir,
        path,
        tensors,
        weight_groups: groups,
        operations,
        groups: by_expert,
        shared_group,
        checkpoint_bytes,
    }
}

struct MoeRun {
    output: Vec<f32>,
    experts: u64,
    execution_us: u128,
    total_us: u128,
}

fn run_moe<B: Backend>(moe: &Moe, token: u32, picks: &[Picked], memory: B, qat: bool) -> MoeRun {
    let started = Instant::now();
    let mut plan = moe.plan();
    if qat {
        plan = plan.with_quantized_input_policy(qat_policy());
    }
    let mut runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(
            moe.path.clone(),
        ))),
        HostStoreCapacity::new(1 << 29),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 29),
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
    // Oracle ranks and weights; the raw score only has to descend (see the header).
    let decision = RoutingDecision::new(
        picks
            .iter()
            .map(|p| {
                ExpertSelection::new(
                    moe.groups[&p.expert],
                    p.rank,
                    (picks.len() - p.rank) as f32,
                    Some(p.weight),
                )
            })
            .collect(),
    );
    let execution = context(token);
    let mut measurements = ExpertMeasurements::default();
    let mut output = None;
    for action in ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution,
            activation: input,
        }),
        Some(&decision),
    )) {
        match action {
            SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                ok(runtime.execute_scheduler_action(action));
            }
            SchedulerAction::PrepareSelectedGroup {
                operation_index,
                execution,
                layer,
                selection,
                work,
                ..
            } => {
                let outcome = runtime.resolve_selected_weights(
                    operation_index,
                    execution,
                    layer,
                    selection,
                    work,
                );
                ok(outcome.result);
            }
            SchedulerAction::ExecuteRouted { .. } => {
                if let SchedulerActionOutcome::Executed { activation, .. } =
                    ok(runtime.execute_expert_scheduler_action(action, &mut measurements))
                {
                    output = Some(activation);
                }
            }
            other => panic!("unexpected action {other:?}"),
        }
    }
    let output = match output {
        Some(v) => v,
        None => panic!("the sparse operation produced no output"),
    };
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    let activation = match runtime.activation_store().activation(output) {
        Some(v) => v,
        None => panic!("output activation is not resident"),
    };
    let span = activation.span();
    let bytes = ok(runtime.device_memory().read(
        activation.allocations()[span.allocation_index()].allocation(),
        span.offset(),
        span.length(),
    ));
    assert!(
        runtime.device_store().group(moe.shared_group).is_some(),
        "the shared expert group was staged"
    );
    MoeRun {
        output: f32_values(&bytes),
        experts: measurements.executed_experts,
        execution_us: measurements.execution_nanoseconds / 1000,
        total_us: started.elapsed().as_micros(),
    }
}

struct SharedProjection {
    weights: Vec<u8>,
    scales: Vec<u8>,
    rows: u64,
    columns: u64,
}

fn run_shared<B: Backend>(
    backend: &mut B,
    x: &[f32],
    limit: f32,
    projections: &[SharedProjection; 3],
    qat: bool,
) -> Vec<f32> {
    let upload = |backend: &mut B, bytes: &[u8]| {
        let mut a = ok(backend.allocate_device_bytes(bytes.len() as u64));
        ok(backend.populate_device_allocation_from_host(&mut a, 0, bytes));
        a
    };
    let mut input = upload(backend, &f32_bytes(x));
    let mut weights = Vec::new();
    for p in projections {
        weights.push((upload(backend, &p.weights), upload(backend, &p.scales)));
    }
    ok(backend.wait());
    let n = projections[0].rows;
    let h = projections[2].rows;
    let mut gate = ok(backend.allocate_device_bytes(n * 4));
    let mut up = ok(backend.allocate_device_bytes(n * 4));
    let mut silu = ok(backend.allocate_device_bytes(n * 4));
    let mut product = ok(backend.allocate_device_bytes(n * 4));
    let mut down = ok(backend.allocate_device_bytes(h * 4));
    // Under the QAT policy the reference quantizes every projection input (`act_quant`),
    // returns BF16 from every projection and casts the weighted activation to BF16.
    let round = |backend: &mut B, a: &mut B::Allocation, elements: u64| {
        if qat {
            let g = ok(atlas_backend::Bf16RoundingGeometry::new(elements));
            ok(backend.execute_bf16_rounding(ok(DeviceAllocationViewMut::new(a, 0, g.bytes())), g));
            ok(backend.wait());
        }
    };
    let quantize = |backend: &mut B, source: &B::Allocation, columns: u64| -> B::Allocation {
        let g = ok(atlas_backend::ActivationQuantizationGeometry::new(
            columns, 128,
        ));
        let mut quantized = ok(backend.allocate_device_bytes(g.output_bytes()));
        ok(backend.execute_activation_quantization(
            ok(DeviceAllocationView::new(source, 0, g.input_bytes())),
            g,
            ok(DeviceAllocationViewMut::new(
                &mut quantized,
                0,
                g.output_bytes(),
            )),
        ));
        ok(backend.wait());
        quantized
    };
    let project = |backend: &mut B,
                   source: &B::Allocation,
                   index: usize,
                   weights: &[(B::Allocation, B::Allocation)],
                   output: &mut B::Allocation| {
        let p = &projections[index];
        let geometry = ok(BlockScaledFp8Geometry::new(p.columns, p.rows));
        let w = ok(DeviceAllocationView::new(
            &weights[index].0,
            0,
            p.weights.len() as u64,
        ));
        let s = ok(DeviceAllocationView::new(
            &weights[index].1,
            0,
            p.scales.len() as u64,
        ));
        if qat {
            let mut quantized = quantize(backend, source, p.columns);
            let values = p.columns * 4;
            let scales = p.columns / 128 * 4;
            ok(
                backend.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                    ok(DeviceAllocationView::new(&quantized, 0, values)),
                    ok(DeviceAllocationView::new(&quantized, values, scales)),
                    w,
                    s,
                    geometry,
                    ok(DeviceAllocationViewMut::new(output, 0, p.rows * 4)),
                ),
            );
            ok(backend.wait());
            ok(backend.release_device_allocation(&mut quantized));
            round(backend, output, p.rows);
        } else {
            ok(backend.execute_block_scaled_fp8_linear_to_f32(
                ok(DeviceAllocationView::new(source, 0, p.columns * 4)),
                w,
                s,
                geometry,
                ok(DeviceAllocationViewMut::new(output, 0, p.rows * 4)),
            ));
            ok(backend.wait());
        }
    };
    project(backend, &input, 0, &weights, &mut gate);
    project(backend, &input, 1, &weights, &mut up);
    ok(backend.execute_silu(
        ok(DeviceAllocationView::new(&gate, 0, n * 4)),
        n,
        limit,
        ok(DeviceAllocationViewMut::new(&mut silu, 0, n * 4)),
    ));
    ok(backend.wait());
    ok(backend.execute_multiply(
        ok(DeviceAllocationView::new(&silu, 0, n * 4)),
        ok(DeviceAllocationView::new(&up, 0, n * 4)),
        n,
        limit,
        ok(DeviceAllocationViewMut::new(&mut product, 0, n * 4)),
    ));
    ok(backend.wait());
    round(backend, &mut product, n);
    project(backend, &product, 2, &weights, &mut down);
    let out = ok(backend.read(&down, 0, h * 4));
    for a in [
        &mut gate,
        &mut up,
        &mut silu,
        &mut product,
        &mut down,
        &mut input,
    ] {
        ok(backend.release_device_allocation(a));
    }
    for (mut w, mut s) in weights {
        ok(backend.release_device_allocation(&mut w));
        ok(backend.release_device_allocation(&mut s));
    }
    f32_values(&out)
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

/// The CPU reference must be bit-exact; ROCm is bit-exact where it can be and
/// otherwise within `1e-5 * (1 + |reference|)` (the GPU `expf` in SiLU).
fn check(label: &str, name: &str, actual: &[f32], expected: &[f32], exact: bool) {
    let mismatches = diff_report(label, name, actual, expected);
    if exact {
        assert_eq!(mismatches, 0, "{label} {name} must be bit-exact");
    } else if mismatches != 0 {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() <= 1e-5 * (1.0 + e.abs()),
                "{label} {name}: {a} vs {e}"
            );
        }
    }
}

fn check_real_moe(qat: bool) {
    let numerics = if qat {
        NumericsMode::UpstreamQat
    } else {
        NumericsMode::F32
    };
    let settings = match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(value) => value,
        Err(error) => panic!("oracle configuration error: {error}"),
    };
    let layers = [0_usize, 3];
    let oracle_started = Instant::now();
    let oracle_checkpoint = ok(Checkpoint::open(&settings.root));
    let args: ModelArgs = ok(model::load_model_args(&oracle_checkpoint));
    assert!(args.n_hash_layers > 0 && args.n_hash_layers <= 3);
    let forward = ok(model::forward(
        &oracle_checkpoint,
        &args,
        &ForwardOptions {
            token: settings.token,
            position: 0,
            layers: layers[1] + 1,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    println!(
        "real_moe token={} hidden={} experts={} top_k={} intermediate={} swiglu_limit={} oracle_us={}",
        settings.token,
        args.dim,
        args.n_routed_experts,
        args.n_activated_experts,
        args.moe_inter_dim,
        args.swiglu_limit,
        oracle_started.elapsed().as_micros()
    );

    let real_index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        settings.root.join("model.safetensors.index.json"),
    )));
    let config: DeepSeekV4FlashConfig = ok(serde_json::from_slice(&ok(std::fs::read(
        settings.root.join("config.json"),
    ))));
    let production = ok(DeepSeekV4FlashAdapter.build_plan(&config, &real_index));
    #[cfg(feature = "rocm")]
    let device = {
        use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
        use atlas_backend_rocm::RocmBackend;
        let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
            Ok(value) => ok(value.parse::<u32>()),
            Err(_) => 0,
        };
        let device = ok(select_device(
            &ok(RocmBackend::new().enumerate_devices()),
            DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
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
        let oracle_ids = match forward.routing_ids(layer) {
            Some(v) => v.to_vec(),
            None => panic!("the oracle produced no routing stage for layer {layer}"),
        };
        let oracle_weights = match forward.routing_weights(layer) {
            Some(v) => v.to_vec(),
            None => panic!("no oracle weights"),
        };
        let oracle_shared = stage_values(&forward, &format!("layer_{layer}_shared"));
        let oracle_out = stage_values(&forward, &format!("layer_{layer}_ffn_out"));

        let mut ascending = oracle_ids.clone();
        ascending.sort_unstable();
        println!(
            "layer {layer}: kind={} oracle_ids_by_rank={oracle_ids:?} ascending={ascending:?}",
            if layer < args.n_hash_layers {
                "hashed(tid2eid)"
            } else {
                "scored(bias)"
            }
        );
        let moe_started = Instant::now();
        let moe = build_moe(
            &real_index,
            &production,
            layer,
            &oracle_ids,
            &x,
            settings.token as usize,
        );
        println!(
            "layer {layer}: expert_and_shared_bytes_read={} checkpoint_copy_us={}",
            moe.checkpoint_bytes,
            moe_started.elapsed().as_micros()
        );
        let limit = args.swiglu_limit;
        let shared_projections: [SharedProjection; 3] = {
            let read = |projection: &str, rows: usize, columns: usize| {
                let base = format!("layers.{layer}.ffn.shared_experts.{projection}");
                let (weights, dtype, _) = payload(&real_index, &format!("{base}.weight"));
                assert_eq!(dtype, StoredDType::F8E4M3);
                let (scales, scale_dtype, _) = payload(&real_index, &format!("{base}.scale"));
                assert_eq!(scale_dtype, StoredDType::F8E8M0);
                SharedProjection {
                    weights,
                    scales,
                    rows: rows as u64,
                    columns: columns as u64,
                }
            };
            [
                read("w1", args.moe_inter_dim, args.dim),
                read("w3", args.moe_inter_dim, args.dim),
                read("w2", args.dim, args.moe_inter_dim),
            ]
        };

        let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 31);
        let picks = route(&mut cpu, &real_index, &args, layer, settings.token, &x);
        assert_eq!(
            picks.iter().map(|p| p.expert).collect::<Vec<_>>(),
            oracle_ids,
            "layer {layer}: the decision ids"
        );
        for pick in &picks {
            assert_eq!(
                pick.weight.to_bits(),
                oracle_weights[pick.rank].to_bits(),
                "layer {layer}: the decision weights"
            );
        }
        assert!(picks.iter().enumerate().all(|(rank, p)| p.rank == rank));
        let label = format!("layer {layer} cpu_vs_oracle");
        let shared = run_shared(&mut cpu, &x, limit, &shared_projections, qat);
        check(&label, "shared_expert", &shared, &oracle_shared, true);
        let run = run_moe(
            &moe,
            settings.token,
            &picks,
            ReferenceDeviceMemory::with_reported_capacity(1 << 31),
            qat,
        );
        assert_eq!(run.experts, args.n_activated_experts as u64);
        println!(
            "layer {layer}: cpu_execution_us={} cpu_total_us={} (includes staging; not a kernel benchmark)",
            run.execution_us, run.total_us
        );
        check(&label, "ffn_out", &run.output, &oracle_out, true);

        #[cfg(feature = "rocm")]
        {
            use atlas_backend_rocm::RocmDeviceMemory;
            let mut gpu = ok(RocmDeviceMemory::open(device.clone()));
            let gpu_picks = route(&mut gpu, &real_index, &args, layer, settings.token, &x);
            assert_eq!(
                gpu_picks.iter().map(|p| p.expert).collect::<Vec<_>>(),
                oracle_ids,
                "layer {layer}: ROCm decision ids"
            );
            for pick in &gpu_picks {
                assert_eq!(pick.weight.to_bits(), oracle_weights[pick.rank].to_bits());
            }
            let label = format!("layer {layer} rocm_vs_oracle");
            let gpu_shared = run_shared(&mut gpu, &x, limit, &shared_projections, qat);
            check(&label, "shared_expert", &gpu_shared, &oracle_shared, false);
            diff_report(
                &format!("layer {layer} rocm_vs_cpu"),
                "shared_expert",
                &gpu_shared,
                &shared,
            );
            let gpu_run = run_moe(
                &moe,
                settings.token,
                &gpu_picks,
                ok(RocmDeviceMemory::open(device.clone())),
                qat,
            );
            println!(
                "layer {layer}: rocm_execution_us={} rocm_total_us={} (includes staging and transfers; not a kernel benchmark)",
                gpu_run.execution_us, gpu_run.total_us
            );
            check(&label, "ffn_out", &gpu_run.output, &oracle_out, false);
            diff_report(
                &format!("layer {layer} rocm_vs_cpu"),
                "ffn_out",
                &gpu_run.output,
                &run.output,
            );
        }
    }
    #[cfg(not(feature = "rocm"))]
    println!("rocm feature disabled: CPU-vs-oracle check only");
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_and_3_moe_with_shared_expert_match_the_oracle_on_cpu_and_rocm() {
    check_real_moe(false);
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_and_3_moe_with_shared_expert_match_the_upstream_qat_oracle_on_cpu_and_rocm() {
    check_real_moe(true);
}
