use std::path::Path;

#[cfg(feature = "rocm")]
use atlas_backend::DeviceKind;
use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceSelection, select_device,
};
use atlas_backend_cpu::{CpuBackend, ReferenceDeviceMemory};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{DynamicBlockFp8Ue8m0Policy, ModelPlan, OutputRounding, QuantizedInputPolicy};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationControl, GenerationObserver,
    GenerationOutcome, GenerationRequest, GenerationStep, HostStoreCapacity, KvCacheStoreCapacity,
    Runtime, RuntimeDeviceCapacity, StageSynchronization, WeightEvictionPolicy,
};
use atlas_tokenizer::{END_OF_SENTENCE_TOKEN, Tokenizer};

use super::{
    args::{ChatArgs, ChatBackend, ChatNumerics},
    capacity::{self, Budget},
    session::{Settings, TurnStats},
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
    }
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

pub fn run(args: &ChatArgs) -> Result<(), CliError> {
    let selection = match args.selection() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let tokenizer = match Tokenizer::from_file(&args.checkpoint.join("tokenizer.json")) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Tokenizer(source)),
    };
    let stop_token = match tokenizer.token_id(END_OF_SENTENCE_TOKEN) {
        Some(value) => value,
        None => return Err(CliError::MissingStopToken),
    };
    let (checkpoint, plan) = match load_plan(&args.checkpoint, args.numerics) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let host_available = match capacity::available_host_bytes() {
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
    match args.backend {
        ChatBackend::Cpu => {
            let devices = match CpuBackend::new().enumerate_devices() {
                Ok(value) => value,
                Err(source) => return Err(CliError::Backend(source)),
            };
            let device = match select(&devices, BackendKind::Cpu, args.select) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let budget = match capacity::budget(&plan, device.total_memory(), host_available, true)
            {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let memory = ReferenceDeviceMemory::with_reported_capacity(
                budget.device_weight_bytes + budget.activation_bytes + budget.kv_cache_bytes,
            );
            let runtime = Runtime::new(
                plan,
                checkpoint,
                HostStoreCapacity::new(budget.host_bytes),
                match device_capacity(budget) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                memory,
            );
            let mut runtime = match runtime {
                Ok(value) => value
                    .with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed)
                    .with_stage_synchronization(CHAT_SYNCHRONIZATION),
                Err(source) => return Err(CliError::Runtime(source)),
            };
            let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| match runtime
                .generate_observed(request, &mut SinkObserver { sink })
            {
                Ok(outcome) => Ok(stats(&outcome)),
                Err(source) => Err(CliError::Generation(source)),
            };
            super::drive(&settings, &tokenizer, &mut generate, "cpu")
        }
        ChatBackend::Rocm => run_rocm(
            args,
            plan,
            checkpoint,
            host_available,
            &settings,
            &tokenizer,
        ),
    }
}

#[cfg(feature = "rocm")]
#[allow(
    clippy::too_many_arguments,
    reason = "each argument is a distinct input of the run"
)]
fn run_rocm(
    args: &ChatArgs,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    host_available: u64,
    settings: &Settings,
    tokenizer: &Tokenizer,
) -> Result<(), CliError> {
    let devices = match RocmBackend::new().enumerate_devices() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    let device = match select(&devices, BackendKind::Rocm, args.select) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let shared = device.kind() != DeviceKind::Discrete;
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
    let budget = match capacity::budget(&plan, device_free, host_available, shared) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let capacity = match device_capacity(budget) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let memory = match RocmDeviceMemory::open(device) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    let mut runtime = match Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(budget.host_bytes),
        capacity,
        memory,
    ) {
        Ok(value) => value
            .with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed)
            .with_stage_synchronization(CHAT_SYNCHRONIZATION),
        Err(source) => return Err(CliError::Runtime(source)),
    };
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| match runtime
        .generate_observed(request, &mut SinkObserver { sink })
    {
        Ok(outcome) => Ok(stats(&outcome)),
        Err(source) => Err(CliError::Generation(source)),
    };
    super::drive(settings, tokenizer, &mut generate, "rocm")
}

#[cfg(not(feature = "rocm"))]
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the ROCm build's signature"
)]
fn run_rocm(
    _args: &ChatArgs,
    _plan: ModelPlan,
    _checkpoint: CheckpointIndex,
    _host_available: u64,
    _settings: &Settings,
    _tokenizer: &Tokenizer,
) -> Result<(), CliError> {
    Err(CliError::RocmFeatureDisabled)
}
