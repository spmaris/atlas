use std::time::Instant;

use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceSelection, ModelBackend,
    SummationOrderBackend, select_device,
};
use atlas_backend_cpu::{CPU_BACKEND, CpuBackend, ReferenceDeviceMemory};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{LinearArithmetic, ModelPlan, Summation};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, GenerationControl,
    GenerationObserver, GenerationOutcome, GenerationRequest, GenerationStep, HostStoreCapacity,
    KvCacheStoreCapacity, RequiredPreloadSummary, Runtime, RuntimeDeviceCapacity, RuntimeError,
    StageSynchronization, TokenSelection, WeightEvictionPolicy,
};
use atlas_tokenizer::Tokenizer;

use super::{
    args::{
        ChatArgs, ChatBackend, ChatNumerics, Drafting, arithmetic_of, resolved_summation,
        summation_of,
    },
    capacity::{self, Budget},
    session::{GenerateFn, Settings, StepRecord, TurnStats},
    stream::TokenSink,
    stream_set::{RuntimeStreams, StreamSet},
    token_classes,
};
use crate::{error::CliError, gguf_model::ModelFiles, model_family::ModelFamily};

/// Chat defers the device waits of a token to one barrier; the output equals per-launch waits.
const CHAT_SYNCHRONIZATION: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

struct SinkObserver<'a> {
    sink: &'a mut dyn TokenSink,
    /// When the first and the latest generated token were reported.
    window: Option<(Instant, Instant)>,
}

impl GenerationObserver for SinkObserver<'_> {
    fn generated(&mut self, step: &GenerationStep) -> GenerationControl {
        let now = Instant::now();
        self.window = Some((self.window.map_or(now, |(first, _)| first), now));
        self.sink.accept(step.selected_token().value())
    }

    fn prompt_token(&mut self, _position: u64) -> GenerationControl {
        self.sink.poll()
    }
}

fn stats(outcome: &GenerationOutcome, generated_window: Option<(Instant, Instant)>) -> TurnStats {
    TurnStats {
        prompt_tokens: outcome.prompt_tokens(),
        reused_tokens: outcome.reused_prompt_tokens(),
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
                selected_logit_bits: step.selected_logit().to_bits(),
                logits_digest: step.logits_digest(),
                summary: step.summary().clone(),
            })
            .collect(),
        generated_window,
    }
}

pub struct Target<'a> {
    pub family: ModelFamily,
    pub files: ModelFiles<'a>,
    pub tokenizer: &'a Tokenizer,
    pub backend: ChatBackend,
    pub select: u32,
    pub numerics: ChatNumerics,
    /// The order asked for; fast arithmetic may override it (`resolved_summation`).
    pub summation: Summation,
    pub arithmetic: LinearArithmetic,
    pub context_rows: u64,
    /// Keep the sequence state between generations (chat) or not (bench).
    pub reuse: bool,
    /// Host bytes for conversations that are not the retained one; `None`
    /// keeps no others.
    pub parking_bytes: Option<u64>,
    /// Draft with the multi-token-prediction head this way.
    pub draft: Option<Drafting>,
}

pub struct DeviceReport {
    pub backend: &'static str,
    pub name: String,
    pub total_memory_bytes: u64,
    /// What the built runtime runs with.
    pub summation: Summation,
    pub arithmetic: LinearArithmetic,
}

impl DeviceReport {
    fn of(backend: &'static str, device: &DeviceInfo) -> Self {
        Self {
            backend,
            name: device.name().to_owned(),
            total_memory_bytes: device.total_memory(),
            summation: Summation::Sequential,
            arithmetic: LinearArithmetic::Precise,
        }
    }
}

/// The start-up loads: the required groups, and under a packed expert pack the
/// routed groups too.
pub type Driver<'a> = dyn FnMut(
        &mut GenerateFn<'_>,
        &DeviceReport,
        &RequiredPreloadSummary,
        Option<&RequiredPreloadSummary>,
    ) -> Result<(), CliError>
    + 'a;

/// Drives a set of sequences decoded together.
pub type StreamsDriver<'a> =
    dyn FnMut(&mut dyn StreamSet, &DeviceReport) -> Result<(), CliError> + 'a;

/// What the built runtime is handed to: one generation at a time, or a stream set.
enum Mode<'d, 'a> {
    Single(&'d mut Driver<'a>),
    Streams(u64, &'d mut StreamsDriver<'a>),
}

impl Mode<'_, '_> {
    #[cfg(feature = "rocm")]
    fn streams(&self) -> u64 {
        match self {
            Self::Single(_) => 1,
            Self::Streams(count, _) => *count,
        }
    }

    fn budget(&self, plan: &ModelPlan, rows: u64, base: Budget) -> Result<Budget, CliError> {
        match self {
            Self::Single(_) => Ok(base),
            Self::Streams(count, _) => crate::bench::streams::budget(plan, rows, *count, base),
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
fn run_on<B: ModelBackend + SummationOrderBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    budget: Budget,
    memory: B,
    target: &Target<'_>,
    mut device: DeviceReport,
    mode: Mode<'_, '_>,
) -> Result<(), CliError> {
    let (arithmetic, rows, draft) = (target.arithmetic, target.context_rows, target.draft);
    let host = HostStoreCapacity::new(budget.host_bytes);
    let capacity = device_capacity(budget)?;
    let runtime = match Runtime::new(plan, checkpoint, host, capacity, memory) {
        Ok(value) => value
            .with_prompt_chunk(budget.prompt_chunk_rows)
            .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
            .with_embedding_source(EmbeddingSource::CheckpointRow)
            .with_stage_synchronization(CHAT_SYNCHRONIZATION),
        Err(source) => return Err(CliError::Runtime(source)),
    };
    let runtime = token_classes::with_token_classes(runtime, target.tokenizer)?;
    let runtime = if target.reuse {
        runtime.with_sequence_reuse(rows)
    } else {
        runtime
    };
    let runtime = runtime.with_conversation_parking(target.parking_bytes);
    let packed = runtime.plan().holds_packed_experts();
    let summation = resolved_summation(arithmetic, target.summation, packed);
    let mut runtime = match runtime.with_summation(summation) {
        Ok(value) => value.with_linear_arithmetic(arithmetic),
        Err(source) => return Err(CliError::Runtime(source)),
    };
    device.summation = runtime.summation();
    device.arithmetic = runtime.linear_arithmetic();
    let device = &device;
    // Required weights load here, through the reader pool, so the first
    // prompt's time to first token does not include them.
    let preload = match runtime.preload_required_weights() {
        Ok(value) => value,
        Err(source) => return Err(CliError::Runtime(source)),
    };
    // A packed expert pack keeps every expert resident: loaded once here, never
    // evicted.
    let resident = if runtime.plan().holds_packed_experts() {
        match runtime.preload_routed_weights() {
            Ok(value) => Some(value),
            Err(RuntimeError::ResidentWeightsDoNotFit {
                required,
                available,
            }) => {
                return Err(CliError::ResidentExpertsDoNotFit {
                    required,
                    available,
                });
            }
            Err(source) => return Err(CliError::Runtime(source)),
        }
    } else {
        None
    };
    if draft.is_some() {
        runtime.enable_qwen4_draft().map_err(CliError::Runtime)?;
    }
    let drive = match mode {
        Mode::Single(drive) => drive,
        Mode::Streams(count, drive) => {
            let mut set = match RuntimeStreams::new(&mut runtime, count, rows) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Generation(source)),
            };
            let driven = drive(&mut set, device);
            let released = set.release().map_err(CliError::Generation);
            return driven.and(released);
        }
    };
    let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
        let mut observer = SinkObserver { sink, window: None };
        match runtime.generate_observed(
            match draft {
                Some(drafting) => drafting.apply(request),
                None => request,
            },
            &mut observer,
        ) {
            Ok(outcome) => Ok(stats(&outcome, observer.window)),
            Err(source) => Err(CliError::Generation(source)),
        }
    };
    drive(&mut generate, device, &preload, resident.as_ref())
}

pub fn run(args: &ChatArgs) -> Result<(), CliError> {
    let selection = match args.selection() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let draft = match args.drafting() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let family = match ModelFamily::detect(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if args.mtp_draft {
        if family != ModelFamily::Qwen4 {
            return Err(CliError::DraftUnavailable("a Qwen4 checkpoint"));
        }
        if !matches!(selection, TokenSelection::Greedy) {
            return Err(CliError::DraftUnavailable(
                "greedy selection (no --temperature, --top-k, --top-p or --seed)",
            ));
        }
    }
    let (tokenizer, stop_token) = match family.load_tokenizer(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let context_rows = match family.context_rows(args.files(), args.context) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let settings = Settings {
        system: args.system.clone(),
        prompt: args.prompt.clone(),
        max_new_tokens: args.max_new_tokens,
        stop_token,
        context_rows,
        selection,
        logits_digests: false,
        render: family.render_options(),
    };
    let target = Target {
        family,
        files: args.files(),
        tokenizer: &tokenizer,
        backend: args.backend,
        select: args.select,
        numerics: args.numerics,
        summation: summation_of(args.parallel_sum),
        arithmetic: arithmetic_of(args.precise),
        context_rows,
        reuse: true,
        parking_bytes: None,
        draft,
    };
    run_target(&target, &mut |generate, device, _preload, _resident| {
        super::drive(&settings, &tokenizer, generate, device.backend)
    })
}

pub fn run_target(target: &Target<'_>, drive: &mut Driver<'_>) -> Result<(), CliError> {
    run_mode(target, Mode::Single(drive))
}

/// Builds the runtime as `run_target` does, sized for `streams` sequences of
/// `context_rows` each, and hands their set to `drive`.
pub fn run_streams_target(
    target: &Target<'_>,
    streams: u64,
    drive: &mut StreamsDriver<'_>,
) -> Result<(), CliError> {
    run_mode(target, Mode::Streams(streams, drive))
}

fn run_mode(target: &Target<'_>, mode: Mode<'_, '_>) -> Result<(), CliError> {
    let (checkpoint, plan) = match target.family.load_plan(target.files, target.numerics) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if target.draft.is_some() {
        capacity::check_draft(&plan)?;
    }
    let host_available = match capacity::available_host_bytes()
        .and_then(|free| capacity::beside_parking(&plan, free, target.parking_bytes))
    {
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
            // The CPU reference reports no device memory: it draws on host memory.
            let budget = match capacity::budget_with(
                &plan,
                (target.context_rows, target.reuse),
                host_available,
                host_available,
                device.kind().memory_model(),
            ) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let budget = match mode.budget(&plan, target.context_rows, budget) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let budget = capacity::with_draft(
                &plan,
                target.context_rows,
                budget,
                target.draft.map(|d| d.policy.depth),
            )?;
            capacity::log_budget(&plan, target.context_rows, budget);
            let memory = ReferenceDeviceMemory::with_reported_capacity(
                budget.device_weight_bytes + budget.activation_bytes + budget.kv_cache_bytes,
            );
            run_on(
                plan,
                checkpoint,
                budget,
                memory,
                target,
                DeviceReport::of("cpu", &device),
                mode,
            )
        }
        ChatBackend::Rocm => run_rocm(target, plan, checkpoint, host_available, mode),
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
    mode: Mode<'_, '_>,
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
    let budget = match capacity::budget_with(
        &plan,
        (target.context_rows, target.reuse),
        device_free,
        host_available,
        device.kind().memory_model(),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let budget = match mode.budget(&plan, target.context_rows, budget) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let budget = capacity::with_draft(
        &plan,
        target.context_rows,
        budget,
        target.draft.map(|d| d.policy.depth),
    )?;
    let budget = capacity::with_prompt_chunk(
        &plan,
        (target.context_rows, mode.streams()),
        budget,
        target.arithmetic,
        target.draft.is_some(),
    )?;
    capacity::log_budget(&plan, target.context_rows, budget);
    let report = DeviceReport::of("rocm", &device);
    let memory = match RocmDeviceMemory::open(device) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Backend(source)),
    };
    run_on(plan, checkpoint, budget, memory, target, report, mode)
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
    _mode: Mode<'_, '_>,
) -> Result<(), CliError> {
    Err(CliError::RocmFeatureDisabled)
}
