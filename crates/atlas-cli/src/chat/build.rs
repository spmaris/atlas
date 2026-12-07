use std::path::Path;

use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceSelection, ModelBackend,
    select_device,
};
use atlas_backend_cpu::{CPU_BACKEND, CpuBackend, ReferenceDeviceMemory};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{DynamicBlockFp8Ue8m0Policy, ModelPlan, OutputRounding, QuantizedInputPolicy};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationControl,
    GenerationObserver, GenerationOutcome, GenerationRequest, GenerationStep, HostStoreCapacity,
    KvCacheStoreCapacity, RequiredPreloadSummary, Runtime, RuntimeDeviceCapacity,
    StageSynchronization, WeightEvictionPolicy,
};
use atlas_tokenizer::{END_OF_SENTENCE_TOKEN, Tokenizer};

use super::{
    args::{ChatArgs, ChatBackend, ChatNumerics},
    capacity::{self, Budget},
    session::{GenerateFn, Settings, StepRecord, TurnStats},
    stream::TokenSink,
};
use crate::{cli, error::CliError};

/// Upstream QAT: 1x128 activation blocks, 1x64 KV non-RoPE blocks, BF16 sublayer outputs.
const QAT_ACTIVATION_BLOCK: u32 = 128;
const QAT_KV_BLOCK: u32 = 64;

/// Chat defers the device waits of a token to one barrier; the output equals per-launch waits.
const CHAT_SYNCHRONIZATION: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

struct SinkObserver<'a> {
    sink: &'a mut dyn TokenSink,
}

impl GenerationObserver for SinkObserver<'_> {
    fn generated(&mut self, step: &GenerationStep) -> GenerationControl {
        self.sink.accept(step.selected_token().value())
    }

    fn prompt_token(&mut self, _position: u64) -> GenerationControl {
        self.sink.poll()
    }
}

fn stats(outcome: &GenerationOutcome) -> TurnStats {
    TurnStats {
        prompt_tokens: outcome.prompt_tokens(),
        generated_tokens: u64::try_from(outcome.tokens().len()).unwrap_or(u64::MAX),
        stop_reason: outcome.stop_reason(),
        prompt_nanoseconds: outcome.prompt_nanoseconds(),
        total_nanoseconds: outcome.total_nanoseconds(),
        steps: outcome
            .steps()
            .iter()
            .map(|step| StepRecord {
                token: step.selected_token().value(),
                latency_nanoseconds: step.latency_nanoseconds(),
                summary: step.summary().clone(),
            })
            .collect(),
    }
}

pub struct Target<'a> {
    pub checkpoint: &'a Path,
    pub backend: ChatBackend,
    pub select: u32,
    pub numerics: ChatNumerics,
}

pub struct DeviceReport {
    pub backend: &'static str,
    pub name: String,
    pub total_memory_bytes: u64,
}

impl DeviceReport {
    fn of(backend: &'static str, device: &DeviceInfo) -> Self {
        Self {
            backend,
            name: device.name().to_owned(),
            total_memory_bytes: device.total_memory(),
        }
    }
}

pub type Driver<'a> = dyn FnMut(&mut GenerateFn<'_>, &DeviceReport, &RequiredPreloadSummary) -> Result<(), CliError>
    + 'a;

pub fn load_tokenizer(root: &Path) -> Result<(Tokenizer, u32), CliError> {
    let tokenizer = match Tokenizer::from_file(&root.join("tokenizer.json")) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Tokenizer(source)),
    };
    let stop_token = match tokenizer.token_id(END_OF_SENTENCE_TOKEN) {
        Some(value) => value,
        None => return Err(CliError::MissingStopToken),
    };
    Ok((tokenizer, stop_token))
}

fn load_plan(
    root: &Path,
    numerics: ChatNumerics,
) -> Result<(CheckpointIndex, ModelPlan), CliError> {
    let config = match cli::read_config::<DeepSeekV4FlashConfig>(&root.join("config.json")) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let checkpoint = match cli::open_checkpoint(&root.join("model.safetensors.index.json")) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let plan = match DeepSeekV4FlashAdapter.build_plan(&config, &checkpoint) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Model(source)),
    };
    match numerics {
        ChatNumerics::F32 => Ok((checkpoint, plan)),
        ChatNumerics::Qat => {
            match DynamicBlockFp8Ue8m0Policy::new(
                QAT_ACTIVATION_BLOCK,
                QAT_KV_BLOCK,
                OutputRounding::Bf16,
            ) {
                Ok(policy) => Ok((
                    checkpoint,
                    plan.with_quantized_input_policy(QuantizedInputPolicy::DynamicBlockFp8Ue8m0(
                        policy,
                    )),
                )),
                Err(source) => Err(CliError::Numerics(source)),
            }
        }
    }
}

fn device_capacity(budget: Budget) -> Result<RuntimeDeviceCapacity, CliError> {
    let partitions = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(budget.device_weight_bytes),
        ActivationStoreCapacity::new(budget.activation_bytes),
    ) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Capacity(source)),
    };
    match partitions.with_kv_caches(KvCacheStoreCapacity::new(budget.kv_cache_bytes)) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Capacity(source)),
    }
}

fn select(
    devices: &[DeviceInfo],
    backend: BackendKind,
    ordinal: u32,
) -> Result<DeviceInfo, CliError> {
    match select_device(
        devices,
        DeviceSelection::Exact(DeviceId::new(backend, ordinal)),
    ) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Backend(source)),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the run"
)]
fn run_on<B: ModelBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    host_capacity: HostStoreCapacity,
    device_capacity: RuntimeDeviceCapacity,
    memory: B,
    device: &DeviceReport,
    drive: &mut Driver<'_>,
) -> Result<(), CliError> {
    let mut runtime = match Runtime::new(plan, checkpoint, host_capacity, device_capacity, memory) {
        Ok(value) => value
            .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
            .with_embedding_source(EmbeddingSource::CheckpointRow)
            .with_stage_synchronization(CHAT_SYNCHRONIZATION),
        Err(source) => return Err(CliError::Runtime(source)),
    };
    // Required weights load here, through the reader pool, so the first
    // prompt's time to first token does not include them.
    let preload = match runtime.preload_required_weights() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Runtime(source)),
    };
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| match runtime
        .generate_observed(request, &mut SinkObserver { sink })
    {
        Ok(outcome) => Ok(stats(&outcome)),
        Err(source) => Err(CliError::Generation(source)),
    };
    drive(&mut generate, device, &preload)
}

pub fn run(args: &ChatArgs) -> Result<(), CliError> {
    let selection = match args.selection() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (tokenizer, stop_token) = match load_tokenizer(&args.checkpoint) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let settings = Settings {
        system: args.system.clone(),
        prompt: args.prompt.clone(),
        max_new_tokens: args.max_new_tokens,
        stop_token,
        context_rows: capacity::CONTEXT_ROWS,
        selection,
    };
    let target = Target {
        checkpoint: &args.checkpoint,
        backend: args.backend,
        select: args.select,
        numerics: args.numerics,
    };
    run_target(&target, &mut |generate, device, _preload| {
        super::drive(&settings, &tokenizer, generate, device.backend)
    })
}

pub fn run_target(target: &Target<'_>, drive: &mut Driver<'_>) -> Result<(), CliError> {
    let (checkpoint, plan) = match load_plan(target.checkpoint, target.numerics) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let host_available = match capacity::available_host_bytes() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match target.backend {
        ChatBackend::Cpu => {
            let devices = match CpuBackend::new().enumerate_devices() {
                Ok(value) => value,
                Err(source) => return Err(CliError::Backend(source)),
            };
            let device = match select(&devices, CPU_BACKEND, target.select) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let budget = match capacity::budget(
                &plan,
                device.total_memory(),
                host_available,
                device.kind().memory_model(),
            ) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let capacity = match device_capacity(budget) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let memory = ReferenceDeviceMemory::with_reported_capacity(
                budget.device_weight_bytes + budget.activation_bytes + budget.kv_cache_bytes,
            );
            run_on(
                plan,
                checkpoint,
                HostStoreCapacity::new(budget.host_bytes),
                capacity,
                memory,
                &DeviceReport::of("cpu", &device),
                drive,
            )
        }
        ChatBackend::Rocm => run_rocm(target, plan, checkpoint, host_available, drive),
    }
}

#[cfg(feature = "rocm")]
#[allow(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the run"
)]
fn run_rocm(
    target: &Target<'_>,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    host_available: u64,
    drive: &mut Driver<'_>,
) -> Result<(), CliError> {
    let devices = match RocmBackend::new().enumerate_devices() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    let device = match select(&devices, ROCM_BACKEND, target.select) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Memory other processes held at start (the desktop) is not ours to size the store from.
    let used = match device.used_memory() {
        Some(value) => value,
        None => {
            tracing::warn!(
                "device memory in use is unavailable; sizing the device budget as if nothing were in use"
            );
            0
        }
    };
    let device_free = device.total_memory().saturating_sub(used);
    let budget = match capacity::budget(
        &plan,
        device_free,
        host_available,
        device.kind().memory_model(),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let capacity = match device_capacity(budget) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let report = DeviceReport::of("rocm", &device);
    let memory = match RocmDeviceMemory::open(device) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    run_on(
        plan,
        checkpoint,
        HostStoreCapacity::new(budget.host_bytes),
        capacity,
        memory,
        &report,
        drive,
    )
}

#[cfg(not(feature = "rocm"))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the ROCm build's signature"
)]
fn run_rocm(
    _target: &Target<'_>,
    _plan: ModelPlan,
    _checkpoint: CheckpointIndex,
    _host_available: u64,
    _drive: &mut Driver<'_>,
) -> Result<(), CliError> {
    Err(CliError::RocmFeatureDisabled)
}
