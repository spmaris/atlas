use super::*;
pub(super) use atlas_testkit::ok;
pub(super) fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub(super) fn context(position: u64) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(92),
        TokenId::new(0),
        TokenPosition::new(position),
    )
}
pub(super) fn fixture(
    capacity: u64,
    faults: ReferenceFaultPlan,
) -> (tempfile::TempDir, Runtime<ReferenceDeviceMemory>) {
    fixture_backend(
        capacity,
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(288 + capacity, faults),
    )
}
pub(super) fn fixture_backend<B: DeviceMemoryBackend>(
    capacity: u64,
    backend: B,
) -> (tempfile::TempDir, Runtime<B>) {
    fixture_with_dtype(capacity, backend, StoredDType::F32)
}
pub(super) fn fixture_with_dtype<B: DeviceMemoryBackend>(
    capacity: u64,
    backend: B,
    weight_dtype: StoredDType,
) -> (tempfile::TempDir, Runtime<B>) {
    fixture_with_kv_bytes(capacity, 0, backend, weight_dtype)
}
/// Same runtime with a KV-cache partition of `kv_bytes`; the backend must
/// report at least `288 + capacity + kv_bytes` bytes.
pub(super) fn fixture_with_kv_bytes<B: DeviceMemoryBackend>(
    capacity: u64,
    kv_bytes: u64,
    backend: B,
    weight_dtype: StoredDType,
) -> (tempfile::TempDir, Runtime<B>) {
    let encode = |values: &[f32]| {
        if weight_dtype == StoredDType::Bf16 {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        } else {
            bytes(values)
        }
    };
    let dir = ok(tempfile::tempdir());
    let path = dir.path().join("prefix.safetensors");
    let names = ["embedding", "norm", "query", "key", "value", "output"];
    let mut data = bytes(&[1.; 4]);
    data.extend(encode(&[2., 4., 6., 8.]));
    let mut specs = vec![];
    let mut members = vec![];
    let mut fields = vec![];
    let mut offset = 0;
    for (i, name) in names.iter().enumerate() {
        let id = TensorId::new(i as u64);
        let shape = if i == 1 {
            vec![4]
        } else if i == 0 {
            vec![1, 4]
        } else {
            vec![4, 4]
        };
        let dtype = if i == 0 {
            StoredDType::F32
        } else {
            weight_dtype
        };
        let dtype_name = if dtype == StoredDType::Bf16 {
            "BF16"
        } else {
            "F32"
        };
        let len = shape.iter().product::<u64>() * if dtype == StoredDType::Bf16 { 2 } else { 4 };
        fields.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype_name}\",\"shape\":{shape:?},\"data_offsets\":[{offset},{}]}}",
            offset + len
        ));
        offset += len;
        specs.push(TensorSpec::new(id, *name, shape, dtype, None));
        if i > 0 {
            members.push(WeightGroupMember::new(id, DENSE_ATTENTION_ROLES[i - 1]));
        }
        if i > 1 {
            let mut matrix = [0.; 16];
            for n in 0..4 {
                matrix[n * 4 + n] = if i == 4 { 2. } else { 1. };
            }
            data.extend(encode(&matrix));
        }
    }
    let header = format!("{{{}}}", fields.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    ok(std::fs::write(&path, file));
    let plan = ok(ModelPlan::new(
        "prefix",
        specs,
        vec![
            WeightGroup::new(
                WeightGroupId::new(0),
                WeightGroupKind::Embedding,
                vec![WeightGroupMember::new(TensorId::new(0), TensorRole::Weight)],
            ),
            WeightGroup::new(
                WeightGroupId::new(1),
                WeightGroupKind::Attention { layer: 0 },
                members,
            ),
        ],
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_attention(
                0,
                WeightGroupId::new(1),
                AttentionPlan::DensePrefix(ok(DenseAttentionPlan::new(4, 2, 2, 2, 3., 10000.))),
            ),
        ],
    ));
    let runtime = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(288),
        ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(288),
            ActivationStoreCapacity::new(capacity),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(kv_bytes))),
        backend,
    ));
    (dir, runtime)
}
pub(super) trait PrefixBackend:
    EmbeddingExecutionBackend
    + LinearExecutionBackend
    + RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + atlas_backend::PrefixAttentionExecutionBackend
    + ResidualExecutionBackend
    + atlas_backend::BlockScaledFp8LinearBackend
    + atlas_backend::UnweightedRmsNormalizationExecutionBackend
    + atlas_backend::TailRotaryExecutionBackend
    + atlas_backend::SinkAttentionExecutionBackend
    + atlas_backend::ActivationQuantizationExecutionBackend
    + atlas_backend::KvFakeQuantizationExecutionBackend
    + atlas_backend::Bf16RoundingExecutionBackend
    + atlas_backend::CompressorPoolExecutionBackend
    + atlas_backend::DeviceCopyExecutionBackend
    + atlas_backend::OverlappedCompressorPoolExecutionBackend
    + atlas_backend::HadamardFp4ExecutionBackend
    + atlas_backend::IndexerScoreExecutionBackend
    + atlas_backend::RowGatherExecutionBackend
    + atlas_backend::ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
    + atlas_backend::BoundedF32ReadbackBackend
{
}
impl<
    T: EmbeddingExecutionBackend
        + LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + atlas_backend::PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + atlas_backend::BlockScaledFp8LinearBackend
        + atlas_backend::UnweightedRmsNormalizationExecutionBackend
        + atlas_backend::TailRotaryExecutionBackend
        + atlas_backend::SinkAttentionExecutionBackend
        + atlas_backend::ActivationQuantizationExecutionBackend
        + atlas_backend::KvFakeQuantizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend
        + atlas_backend::BoundedF32ReadbackBackend,
> PrefixBackend for T
{
}
pub(super) fn prepare<B: PrefixBackend>(r: &mut Runtime<B>) -> ActivationId {
    let mut input = None;
    for a in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(a))
        {
            input = Some(activation);
        }
    }
    let input = input.expect("embedding");
    for a in ok(r.next_actions(
        1,
        Some(OperationInput::Activation {
            execution: context(0),
            activation: input,
        }),
        None,
    )) {
        if !matches!(a, SchedulerAction::Execute { .. }) {
            ok(r.execute_attention_scheduler_action(a));
        }
    }
    input
}
pub(super) fn run<B: PrefixBackend>(
    r: &mut Runtime<B>,
    input: ActivationId,
) -> Result<SchedulerActionOutcome, RuntimeError> {
    r.execute_attention_scheduler_action(SchedulerAction::Execute {
        operation_index: 1,
        input: OperationInput::Activation {
            execution: context(0),
            activation: input,
        },
    })
}
pub(super) fn read(r: &Runtime<ReferenceDeviceMemory>, id: ActivationId) -> Vec<u8> {
    let a = r.activation_store().activation(id).expect("activation");
    ok(r.device_memory().read_allocation_bytes(
        a.allocations()[a.span().allocation_index()].allocation(),
        a.span().offset(),
        a.span().length(),
    ))
}
pub(super) fn assert_preserved(r: &Runtime<ReferenceDeviceMemory>, input: ActivationId) {
    assert_eq!(read(r, input), bytes(&[1.; 4]));
    for index in 0..6 {
        let group = r
            .device_store()
            .group(WeightGroupId::new(if index == 0 { 0 } else { 1 }))
            .expect("resident weights");
        let tensor = group.tensor(TensorId::new(index)).expect("resident tensor");
        let span = tensor.span();
        let actual = ok(r.device_memory().read_allocation_bytes(
            group.allocations()[span.allocation_index()].allocation(),
            span.offset(),
            span.length(),
        ));
        let expected = if index == 0 {
            bytes(&[1.; 4])
        } else if index == 1 {
            bytes(&[2., 4., 6., 8.])
        } else {
            let mut matrix = [0.; 16];
            for n in 0..4 {
                matrix[n * 4 + n] = if index == 4 { 2. } else { 1. };
            }
            bytes(&matrix)
        };
        assert_eq!(actual, expected, "weight {index}");
    }
}
