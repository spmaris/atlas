#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;
use atlas_testkit::latent_fixture as fixture;

use std::collections::BTreeMap;
use std::time::Instant;

use atlas_backend::{
    BackendError, BlockScaledFp8Geometry, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend,
    DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend,
    EmbeddingExecutionBackend, HyperConnectionExecutionBackend, LinearExecutionBackend,
    MultiplyExecutionBackend, PackedF4ExecutionBackend, ResidualExecutionBackend,
    RmsNormalizationExecutionBackend, RotaryExecutionBackend, RouterScoreReadbackBackend,
    ScaleExecutionBackend, SiluExecutionBackend, SingleTokenAttentionExecutionBackend,
    SinkAttentionExecutionBackend, SinkAttentionGeometry, TailRotaryExecutionBackend,
    TailRotaryGeometry, UnweightedRmsGeometry, UnweightedRmsNormalizationExecutionBackend,
    YarnParameters,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{
    ActivationId, ExecutionContext, ExecutionTraceId, LatentSinkAttentionPlan, StoredDType,
    TensorSpec, TokenId, TokenPosition, WeightGroup, WeightGroupId,
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, OperationInput, Runtime,
    RuntimeDeviceCapacity, SchedulerAction, SchedulerActionOutcome,
};
use fixture::{f32_values, ok, spec_of, ulp_distance};
use oracle::config::{ModelArgs, NumericsMode, OracleSettings};
use oracle::model::{self, ForwardOptions};
use oracle::safetensors::{Checkpoint, TensorSpec as OracleTensor, write_safetensors};
use oracle::summary::StageValue;

const INPUT: &str = "test.attn_input";

fn qat_policy() -> atlas_core::QuantizedInputPolicy {
    atlas_core::QuantizedInputPolicy::DynamicBlockFp8Ue8m0(ok(
        atlas_core::DynamicBlockFp8Ue8m0Policy::new(128, 64, atlas_core::OutputRounding::Bf16),
    ))
}

/// Relative tolerance of the ROCm stages that follow the GPU `expf` under QAT (the measured
/// difference on layers 0, 2 and 3 is zero: the BF16 rounding absorbs the last-bit `expf`
/// difference; a BF16 flip would be 2^-8 relative and, reaching the next activation
/// quantization, up to an E4M3 step of 2^-3). Kept at the F32 bound so any such flip is reported: one BF16 flip
/// (2^-8) can reach the next activation quantization (an E4M3 step is 2^-3 relative).
#[cfg(feature = "rocm")]
const QAT_ROCM_TOLERANCE: f64 = 1e-5;

trait Readable: DeviceMemoryBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError>;
}

impl Readable for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

#[cfg(feature = "rocm")]
impl Readable for atlas_backend_rocm::RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

trait Backend:
    Readable
    + EmbeddingExecutionBackend
    + LinearExecutionBackend
    + RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + atlas_backend::PrefixAttentionExecutionBackend
    + ResidualExecutionBackend
    + RouterScoreReadbackBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
    + PackedF4ExecutionBackend
    + HyperConnectionExecutionBackend
    + BlockScaledFp8LinearBackend
    + UnweightedRmsNormalizationExecutionBackend
    + TailRotaryExecutionBackend
    + SinkAttentionExecutionBackend
    + atlas_backend::ActivationQuantizationExecutionBackend
    + atlas_backend::KvFakeQuantizationExecutionBackend
    + atlas_backend::Bf16RoundingExecutionBackend
    + atlas_backend::CompressorPoolExecutionBackend
    + atlas_backend::DeviceCopyExecutionBackend
    + BoundedF32ReadbackBackend
    + atlas_backend::HostCopyBackend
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
{
}

impl<T> Backend for T where
    T: Readable
        + EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + RouterScoreReadbackBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend
        + PackedF4ExecutionBackend
        + HyperConnectionExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + atlas_backend::ActivationQuantizationExecutionBackend
        + atlas_backend::KvFakeQuantizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + BoundedF32ReadbackBackend
        + atlas_backend::HostCopyBackend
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

/// the oracle's row. Every payload is read from the real checkpoint with the
/// production exact-length read, then written byte for byte into one scratch
/// SafeTensors file (the production index refuses shard links that escape its
/// root, so the real shards cannot simply be linked in).
struct Scratch {
    _dir: tempfile::TempDir,
    path: std::path::PathBuf,
    index: CheckpointIndex,
}

fn dtype_name(dtype: StoredDType) -> &'static str {
    match dtype {
        StoredDType::F32 => "F32",
        StoredDType::Bf16 => "BF16",
        StoredDType::F8E4M3 => "F8_E4M3",
        StoredDType::F8E8M0 => "F8_E8M0",
        other => panic!("unexpected dtype {other:?} in an attention group"),
    }
}

fn scratch(real: &CheckpointIndex, names: &[String], input: &[f32]) -> Scratch {
    let dir = ok(tempfile::tempdir());
    let mut tensors = Vec::new();
    for name in names {
        let indexed = match real.tensor_by_name(name) {
            Some(v) => v,
            None => panic!("tensor {name} is missing from the checkpoint"),
        };
        let bytes = indexed.shape().iter().product::<u64>()
            * u64::from(indexed.dtype().bits_per_element())
            / 8;
        tensors.push(OracleTensor::new(
            name,
            dtype_name(indexed.dtype()),
            indexed.shape().iter().map(|d| *d as usize).collect(),
            ok(real.read_tensor_payload_exact(name, bytes))
                .bytes()
                .to_vec(),
        ));
    }
    tensors.push(OracleTensor::new(
        INPUT,
        "F32",
        vec![1, input.len()],
        fixture::f32_bytes(input),
    ));
    let path = dir.path().join("attention.safetensors");
    ok(write_safetensors(&path, &tensors));
    let index = ok(CheckpointIndex::open(CheckpointSource::SingleFile(
        path.clone(),
    )));
    Scratch {
        _dir: dir,
        path,
        index,
    }
}

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(6255),
        TokenId::new(0),
        TokenPosition::new(0),
    )
}

struct RuntimeRun {
    output: Vec<f32>,
    group_bytes: u64,
    microseconds: u128,
}

fn run_runtime<B: Backend>(
    scratch: &Scratch,
    attention: &(Vec<TensorSpec>, WeightGroup, LatentSinkAttentionPlan),
    layer: usize,
    hidden: u64,
    memory: B,
    qat: bool,
) -> RuntimeRun {
    let input_spec = spec_of(&scratch.index, INPUT, None);
    let mut plan = fixture::attention_model_from(attention.clone(), input_spec, layer);
    if qat {
        plan = plan.with_quantized_input_policy(qat_policy());
    }
    let group_bytes: u64 = attention
        .0
        .iter()
        .map(|t| {
            t.shape().iter().product::<u64>() * u64::from(t.stored_dtype().bits_per_element()) / 8
        })
        .sum();
    let mut runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(
            scratch.path.clone(),
        ))),
        HostStoreCapacity::new(1 << 29),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 29),
            ActivationStoreCapacity::new(1 << 24),
        )),
        memory,
    ));
    let mut input: Option<ActivationId> = None;
    for action in ok(runtime.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(),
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
    let mut output = None;
    for action in ok(runtime.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(),
            activation: input,
        }),
        None,
    )) {
        let execute = matches!(action, SchedulerAction::Execute { .. });
        let outcome = ok(runtime.execute_attention_scheduler_action(action));
        if execute && let SchedulerActionOutcome::Executed { activation, .. } = outcome {
            output = Some(activation);
        }
    }
    let microseconds = started.elapsed().as_micros();
    let id = match output {
        Some(v) => v,
        None => panic!("the attention published no output"),
    };
    let stored = match runtime.activation_store().activation(id) {
        Some(v) => v,
        None => panic!("the output is not resident"),
    };
    let span = stored.span();
    let bytes = ok(runtime.device_memory().read(
        stored.allocations()[span.allocation_index()].allocation(),
        span.offset() + span.length(),
    ));
    let values = f32_values(&bytes[span.offset() as usize..]);
    assert_eq!(values.len() as u64, hidden);
    assert_eq!(
        runtime.activation_store().resident_bytes(),
        2 * hidden * 4,
        "intermediates leaked"
    );
    assert_eq!(runtime.activation_store().quarantined_bytes(), 0);
    RuntimeRun {
        output: values,
        group_bytes,
        microseconds,
    }
}

struct Chain {
    q: Vec<f32>,
    kv: Vec<f32>,
    #[cfg(feature = "rocm")]
    q_stages: Vec<(&'static str, Vec<f32>)>,
    #[cfg(feature = "rocm")]
    o_stages: Vec<(&'static str, Vec<f32>)>,
}

fn upload<B: DeviceMemoryBackend>(backend: &mut B, bytes: &[u8]) -> B::Allocation {
    let mut a = ok(backend.allocate_device_bytes(bytes.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut a, 0, bytes));
    a
}

fn full<A: DeviceAllocation>(a: &A) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn run_chain<B: Backend>(
    backend: &mut B,
    index: &CheckpointIndex,
    plan: LatentSinkAttentionPlan,
    layer: usize,
    x: &[f32],
    qat: bool,
) -> Chain {
    let prefix = format!("layers.{layer}.attn");
    let read = |name: &str| -> Vec<u8> {
        let indexed = match index.tensor_by_name(name) {
            Some(v) => v,
            None => panic!("tensor {name} is missing"),
        };
        let bytes = indexed.shape().iter().product::<u64>()
            * u64::from(indexed.dtype().bits_per_element())
            / 8;
        ok(index.read_tensor_payload_exact(name, bytes))
            .bytes()
            .to_vec()
    };
    let dtype_of = |name: &str| match index.tensor_by_name(name) {
        Some(v) => v.dtype(),
        None => panic!("tensor {name} is missing"),
    };
    let (hidden, rank, query, head_dim) = (
        plan.hidden_size(),
        plan.query_rank(),
        plan.query_width(),
        plan.head_dimension(),
    );
    let input = upload(backend, &fixture::f32_bytes(x));
    // Under the QAT policy every projection output, norm and rotation is rounded to BF16 in
    // place, exactly where the reference returns BF16.
    let round = |backend: &mut B, a: &mut B::Allocation, elements: u64| {
        if qat {
            let g = ok(atlas_backend::Bf16RoundingGeometry::new(elements));
            ok(backend.execute_bf16_rounding(ok(DeviceAllocationViewMut::new(a, 0, g.bytes())), g));
            ok(backend.wait());
        }
    };
    let fp8 = |backend: &mut B,
               name: &str,
               source: &B::Allocation,
               in_features: u64,
               out_features: u64|
     -> B::Allocation {
        let geometry = ok(BlockScaledFp8Geometry::new(in_features, out_features));
        let weight = upload(backend, &read(&format!("{prefix}.{name}.weight")));
        let scale = upload(backend, &read(&format!("{prefix}.{name}.scale")));
        let mut out = ok(backend.allocate_device_bytes(geometry.output_bytes()));
        ok(backend.wait());
        if qat {
            let q = ok(atlas_backend::ActivationQuantizationGeometry::new(
                in_features,
                128,
            ));
            let mut quantized = ok(backend.allocate_device_bytes(q.output_bytes()));
            ok(backend.execute_activation_quantization(
                ok(DeviceAllocationView::new(source, 0, q.input_bytes())),
                q,
                ok(DeviceAllocationViewMut::new(
                    &mut quantized,
                    0,
                    q.output_bytes(),
                )),
            ));
            ok(backend.wait());
            ok(
                backend.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                    ok(DeviceAllocationView::new(&quantized, 0, q.values_bytes())),
                    ok(DeviceAllocationView::new(
                        &quantized,
                        q.values_bytes(),
                        q.scales_bytes(),
                    )),
                    full(&weight),
                    full(&scale),
                    geometry,
                    ok(DeviceAllocationViewMut::new(
                        &mut out,
                        0,
                        geometry.output_bytes(),
                    )),
                ),
            );
            ok(backend.wait());
            ok(backend.release_device_allocation(&mut quantized));
            round(backend, &mut out, out_features);
            return out;
        }
        ok(backend.execute_block_scaled_fp8_linear_to_f32(
            ok(DeviceAllocationView::new(source, 0, geometry.input_bytes())),
            full(&weight),
            full(&scale),
            geometry,
            ok(DeviceAllocationViewMut::new(
                &mut out,
                0,
                geometry.output_bytes(),
            )),
        ));
        ok(backend.wait());
        out
    };
    let weighted_rms = |backend: &mut B, name: &str, source: &B::Allocation, features: u64| {
        let norm_name = format!("{prefix}.{name}.weight");
        let dtype = dtype_of(&norm_name);
        let weights = upload(backend, &read(&norm_name));
        let mut out = ok(backend.allocate_device_bytes(features * 4));
        ok(backend.wait());
        ok(backend.execute_rms_normalization(
            ok(DeviceAllocationView::new(source, 0, features * 4)),
            full(&weights),
            features,
            dtype,
            plan.epsilon(),
            ok(DeviceAllocationViewMut::new(&mut out, 0, features * 4)),
        ));
        ok(backend.wait());
        round(backend, &mut out, features);
        out
    };
    let rotary = |backend: &mut B, source: &B::Allocation, rows: u64, inverse: bool| {
        let yarn = plan.rope().yarn().map(|y| {
            ok(YarnParameters::new(
                y.factor(),
                y.original_sequence_length(),
                y.beta_fast(),
                y.beta_slow(),
            ))
        });
        let geometry = ok(TailRotaryGeometry::new(
            rows,
            head_dim,
            plan.rotary_dimensions(),
            plan.rope().base(),
            yarn,
            0,
            inverse,
        ));
        let mut out = ok(backend.allocate_device_bytes(geometry.bytes()));
        ok(backend.execute_tail_rotary(
            ok(DeviceAllocationView::new(source, 0, geometry.bytes())),
            geometry,
            ok(DeviceAllocationViewMut::new(&mut out, 0, geometry.bytes())),
        ));
        ok(backend.wait());
        round(backend, &mut out, geometry.bytes() / 4);
        out
    };
    let qa = fp8(backend, "wq_a", &input, hidden, rank);
    let qr = weighted_rms(backend, "q_norm", &qa, rank);
    let q0 = fp8(backend, "wq_b", &qr, rank, query);
    let mut head = ok(UnweightedRmsGeometry::new(
        plan.heads(),
        head_dim,
        plan.epsilon(),
    ));
    if qat {
        head = head.with_bf16_rounding();
    }
    let mut q1 = ok(backend.allocate_device_bytes(head.bytes()));
    ok(backend.execute_unweighted_rms_normalization(
        ok(DeviceAllocationView::new(&q0, 0, head.bytes())),
        head,
        ok(DeviceAllocationViewMut::new(&mut q1, 0, head.bytes())),
    ));
    ok(backend.wait());
    let q2 = rotary(backend, &q1, plan.heads(), false);
    let kva = fp8(backend, "wkv", &input, hidden, head_dim);
    let kv0 = weighted_rms(backend, "kv_norm", &kva, head_dim);
    let mut kv1 = rotary(backend, &kv0, 1, false);
    if qat {
        // `kv[..., :-rope_dim]` is fake-quantized in blocks of 64.
        let g = ok(atlas_backend::KvFakeQuantizationGeometry::new(
            head_dim - plan.rotary_dimensions(),
            64,
        ));
        ok(backend.execute_kv_fake_quantization(
            ok(DeviceAllocationViewMut::new(&mut kv1, 0, g.bytes())),
            g,
        ));
        ok(backend.wait());
    }
    let sink_name = format!("{prefix}.attn_sink");
    let sinks = upload(backend, &read(&sink_name));
    let mut attention = ok(SinkAttentionGeometry::new(
        plan.heads(),
        head_dim,
        1,
        dtype_of(&sink_name),
    ));
    if qat {
        attention = attention.with_bf16_rounding();
    }
    let mut o0 = ok(backend.allocate_device_bytes(attention.query_bytes()));
    ok(backend.wait());
    ok(backend.execute_sink_attention(
        ok(DeviceAllocationView::new(&q2, 0, attention.query_bytes())),
        ok(DeviceAllocationView::new(&kv1, 0, attention.key_bytes())),
        full(&sinks),
        attention,
        ok(DeviceAllocationViewMut::new(
            &mut o0,
            0,
            attention.query_bytes(),
        )),
    ));
    ok(backend.wait());
    let o1 = rotary(backend, &o0, plan.heads(), true);
    let group_call = ok(BlockScaledFp8Geometry::new(
        plan.group_width(),
        plan.output_rank(),
    ));
    let wo_a_weight = upload(backend, &read(&format!("{prefix}.wo_a.weight")));
    let wo_a_scale = upload(backend, &read(&format!("{prefix}.wo_a.scale")));
    let mut latent = ok(backend.allocate_device_bytes(plan.latent_width() * 4));
    ok(backend.wait());
    for group in 0..plan.output_groups() {
        ok(backend.execute_block_scaled_fp8_linear_to_f32(
            ok(DeviceAllocationView::new(
                &o1,
                group * group_call.input_bytes(),
                group_call.input_bytes(),
            )),
            ok(DeviceAllocationView::new(
                &wo_a_weight,
                group * group_call.weight_bytes(),
                group_call.weight_bytes(),
            )),
            ok(DeviceAllocationView::new(
                &wo_a_scale,
                group * group_call.scale_bytes(),
                group_call.scale_bytes(),
            )),
            group_call,
            ok(DeviceAllocationViewMut::new(
                &mut latent,
                group * group_call.output_bytes(),
                group_call.output_bytes(),
            )),
        ));
    }
    ok(backend.wait());
    round(backend, &mut latent, plan.latent_width());
    let attn_out = fp8(backend, "wo_b", &latent, plan.latent_width(), hidden);
    #[cfg(feature = "rocm")]
    let stage = |backend: &mut B, a: &B::Allocation, count: u64| {
        f32_values(&ok(backend.read(a, count * 4)))
    };
    #[cfg(feature = "rocm")]
    let o_stages = vec![
        ("o_attention", stage(backend, &o0, query)),
        ("o_inverse_rope", stage(backend, &o1, query)),
        ("latent", stage(backend, &latent, plan.latent_width())),
        ("attn_out", stage(backend, &attn_out, hidden)),
    ];
    #[cfg(feature = "rocm")]
    let q_stages = vec![
        ("qa", stage(backend, &qa, rank)),
        ("qr", stage(backend, &qr, rank)),
        ("q_raw", stage(backend, &q0, query)),
        ("q_head_rms", stage(backend, &q1, query)),
        ("q_rope", stage(backend, &q2, query)),
    ];
    let chain = Chain {
        #[cfg(feature = "rocm")]
        q_stages,
        #[cfg(feature = "rocm")]
        o_stages,
        q: f32_values(&ok(backend.read(&q2, query * 4))),
        kv: f32_values(&ok(backend.read(&kv1, head_dim * 4))),
    };
    for mut a in [
        input,
        qa,
        qr,
        q0,
        q1,
        q2,
        kva,
        kv0,
        kv1,
        sinks,
        o0,
        o1,
        wo_a_weight,
        wo_a_scale,
        latent,
        attn_out,
    ] {
        ok(backend.release_device_allocation(&mut a));
    }
    chain
}

#[derive(Default)]
struct Diff {
    max_abs: f64,
    max_rel: f64,
    max_ulp: u64,
    mismatches: usize,
    total: usize,
}

fn compare(name: &str, actual: &[f32], reference: &[f32], bit_exact: bool) -> Diff {
    compare_within(name, actual, reference, bit_exact, 1e-5)
}

fn compare_within(
    name: &str,
    actual: &[f32],
    reference: &[f32],
    bit_exact: bool,
    tolerance: f64,
) -> Diff {
    assert_eq!(actual.len(), reference.len(), "{name} length");
    let mut diff = Diff::default();
    for (index, (a, e)) in actual.iter().zip(reference).enumerate() {
        assert!(a.is_finite() && e.is_finite(), "{name}[{index}] not finite");
        let abs = (f64::from(*a) - f64::from(*e)).abs();
        diff.max_abs = diff.max_abs.max(abs);
        diff.max_rel = diff
            .max_rel
            .max(abs / f64::from(e.abs()).max(f64::from(f32::MIN_POSITIVE)));
        diff.max_ulp = diff.max_ulp.max(ulp_distance(*a, *e));
        diff.total += 1;
        if a.to_bits() != e.to_bits() {
            diff.mismatches += 1;
        }
        if bit_exact {
            assert_eq!(a.to_bits(), e.to_bits(), "{name}[{index}]: {a} vs {e}");
        } else {
            assert!(
                abs <= tolerance * (1.0 + f64::from(e.abs())),
                "{name}[{index}]: {a} vs {e}"
            );
        }
    }
    diff
}

fn report(label: &str, name: &str, diff: &Diff) {
    println!(
        "{label} {name}: values={} bit_mismatches={} max_abs={:e} max_rel={:e} max_ulp={}",
        diff.total, diff.mismatches, diff.max_abs, diff.max_rel, diff.max_ulp
    );
}

fn layer_names(attention: &(Vec<TensorSpec>, WeightGroup, LatentSinkAttentionPlan)) -> Vec<String> {
    attention.0.iter().map(|t| t.name().to_owned()).collect()
}

fn check_real_layers(qat: bool) {
    let numerics = if qat {
        NumericsMode::UpstreamQat
    } else {
        NumericsMode::F32
    };
    let settings = match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(value) => value,
        Err(error) => panic!("oracle configuration error: {error}"),
    };
    let layers = [0_usize, 2, 3];

    let oracle_started = Instant::now();
    let oracle_checkpoint = ok(Checkpoint::open(&settings.root));
    let args: ModelArgs = ok(model::load_model_args(&oracle_checkpoint));
    let forward = ok(model::forward(
        &oracle_checkpoint,
        &args,
        &ForwardOptions {
            token: settings.token,
            position: 0,
            layers: 4,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ));
    let oracle_us = oracle_started.elapsed().as_micros();
    println!(
        "real_latent_attention token={} hidden={} heads={} head_dim={} rope_dims={} q_rank={} o_groups={} o_rank={} oracle_us={oracle_us}",
        settings.token,
        args.dim,
        args.n_heads,
        args.head_dim,
        args.rope_head_dim,
        args.q_lora_rank,
        args.o_groups,
        args.o_lora_rank
    );

    let real_index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        settings.root.join("model.safetensors.index.json"),
    )));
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
        let ratio = args.compress_ratios[layer];
        let x = stage_values(&forward, &format!("layer_{layer}_attn_norm"));
        let q_expected = stage_values(&forward, &format!("layer_{layer}_attn_q"));
        let kv_expected = stage_values(&forward, &format!("layer_{layer}_attn_kv"));
        let out_expected = stage_values(&forward, &format!("layer_{layer}_attn_out"));
        assert_eq!(x.len(), args.dim);

        let attention = fixture::latent_group(&real_index, &args, layer, WeightGroupId::new(1));
        let members = attention.1.members().len();
        let scratch = scratch(&real_index, &layer_names(&attention), &x);
        println!(
            "layer {layer}: compress_ratio={ratio} indexer={} group_members={members}",
            ratio == 4
        );
        assert_eq!(
            members,
            if ratio == 4 {
                24
            } else if ratio != 0 {
                17
            } else {
                13
            }
        );

        let cpu_started = Instant::now();
        let cpu = run_runtime(
            &scratch,
            &attention,
            layer,
            args.dim as u64,
            ReferenceDeviceMemory::with_reported_capacity(1 << 31),
            qat,
        );
        let cpu_total_us = cpu_started.elapsed().as_micros();
        let chain_started = Instant::now();
        let cpu_chain = run_chain(
            &mut ReferenceDeviceMemory::with_reported_capacity(1 << 31),
            &scratch.index,
            attention.2,
            layer,
            &x,
            qat,
        );
        let chain_us = chain_started.elapsed().as_micros();
        println!(
            "layer {layer}: weight_group_bytes={} activation_bytes_in={} activation_bytes_out={} cpu_runtime_attention_us={} cpu_runtime_total_us={cpu_total_us} cpu_chain_us={chain_us}",
            cpu.group_bytes,
            args.dim * 4,
            args.dim * 4,
            cpu.microseconds,
        );
        for (name, actual, reference) in [
            ("attn_q", &cpu_chain.q, &q_expected),
            ("attn_kv", &cpu_chain.kv, &kv_expected),
            ("attn_out", &cpu.output, &out_expected),
        ] {
            report(
                &format!("layer {layer} cpu_vs_oracle"),
                name,
                &compare(
                    &format!("layer {layer} cpu {name}"),
                    actual,
                    reference,
                    true,
                ),
            );
        }

        #[cfg(feature = "rocm")]
        {
            use atlas_backend_rocm::RocmDeviceMemory;
            let tolerance = if qat { QAT_ROCM_TOLERANCE } else { 1e-5 };
            let gpu_started = Instant::now();
            let gpu = run_runtime(
                &scratch,
                &attention,
                layer,
                args.dim as u64,
                ok(RocmDeviceMemory::open(device.clone())),
                qat,
            );
            let gpu_total_us = gpu_started.elapsed().as_micros();
            let gpu_chain = run_chain(
                &mut ok(RocmDeviceMemory::open(device.clone())),
                &scratch.index,
                attention.2,
                layer,
                &x,
                qat,
            );
            println!(
                "layer {layer}: rocm_runtime_attention_us={} rocm_runtime_total_us={gpu_total_us} (includes staging and transfers; not a kernel benchmark)",
                gpu.microseconds
            );
            // Per-stage ROCm-vs-CPU diagnostics of the whole chain. Every stage
            // up to and including the rotary of q is correctly rounded on both
            // devices and must be bit-identical; from the sink attention on,
            // `expf` is the one transcendental whose last bits can differ
            // from the CPU's libm, so those stages keep the documented tolerance.
            for ((name, g), (_, c)) in gpu_chain.q_stages.iter().zip(&cpu_chain.q_stages) {
                report(
                    &format!("layer {layer} rocm_vs_cpu"),
                    name,
                    &compare(&format!("layer {layer} rocm vs cpu {name}"), g, c, true),
                );
                if *name == "q_head_rms" {
                    let per_head: Vec<usize> = g
                        .chunks(args.head_dim)
                        .zip(c.chunks(args.head_dim))
                        .map(|(a, b)| {
                            a.iter()
                                .zip(b)
                                .filter(|(x, y)| x.to_bits() != y.to_bits())
                                .count()
                        })
                        .collect();
                    println!(
                        "layer {layer} rocm_vs_cpu q_head_rms per-head mismatches: {per_head:?}"
                    );
                }
            }
            for ((name, g), (_, c)) in gpu_chain.o_stages.iter().zip(&cpu_chain.o_stages) {
                report(
                    &format!("layer {layer} rocm_vs_cpu"),
                    name,
                    &compare_within(
                        &format!("layer {layer} rocm vs cpu {name}"),
                        g,
                        c,
                        false,
                        tolerance,
                    ),
                );
            }
            for (name, actual, reference, exact) in [
                ("attn_q", &gpu_chain.q, &q_expected, true),
                ("attn_kv", &gpu_chain.kv, &kv_expected, true),
                ("attn_out", &gpu.output, &out_expected, false),
            ] {
                report(
                    &format!("layer {layer} rocm_vs_oracle"),
                    name,
                    &compare_within(
                        &format!("layer {layer} rocm {name}"),
                        actual,
                        reference,
                        exact,
                        tolerance,
                    ),
                );
            }
            report(
                &format!("layer {layer} rocm_vs_cpu"),
                "attn_out",
                &compare_within(
                    &format!("layer {layer} rocm vs cpu attn_out"),
                    &gpu.output,
                    &cpu.output,
                    false,
                    tolerance,
                ),
            );
        }
    }
    #[cfg(not(feature = "rocm"))]
    println!("rocm feature disabled: CPU-vs-oracle check only");
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_2_3_attention_matches_oracle_on_cpu_and_rocm() {
    check_real_layers(false);
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layers_0_2_3_attention_matches_the_upstream_qat_oracle_on_cpu_and_rocm() {
    check_real_layers(true);
}
