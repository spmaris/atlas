//! `bench --streams N`: N prompts decoded together, one token of each per step.

use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceSelection, ModelBackend,
    SummationOrderBackend, select_device,
};
use atlas_backend_cpu::{CPU_BACKEND, CpuBackend, ReferenceDeviceMemory};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::ModelPlan;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, RuntimeError, StageSynchronization,
    WeightEvictionPolicy, generation_state_bytes, qwen4_streams_bytes,
};

use atlas_tokenizer::Tokenizer;

#[cfg(feature = "rocm")]
use crate::chat::host_layers::{self, Layers, Machine, Wanted};

use super::{
    args::BenchArgs, draft_vocab, emit, mtp, pair, prompts::PromptSet, streams_alone, streams_run,
};
use crate::{
    chat::{
        args::{ChatBackend, Drafting, arithmetic_of, resolved_summation, summation_of},
        capacity::{self, Budget},
        conversation::Conversation,
    },
    error::{CliError, DEVICE_MEMORY_FOR_STREAM_STATES},
    model_family::ModelFamily,
};

/// The same deferred device waits chat runs with.
const SYNCHRONIZATION: StageSynchronization = StageSynchronization::Deferred {
    experts: true,
    rest: true,
};

/// What one batch run needs besides the runtime.
pub struct Inputs<'a> {
    pub args: &'a BenchArgs,
    /// How `--mtp-draft` drafts; `None` without it.
    pub draft: Option<Drafting>,
    pub prompts: Vec<Vec<atlas_core::TokenId>>,
    pub stop_token: u32,
    pub context_rows: u64,
    /// Total device memory, 0 when the backend has no card; picks the sensors.
    pub device_memory_bytes: u64,
    /// Device memory in use now, when the backend reports it.
    pub used_memory: &'a dyn Fn() -> Option<u64>,
}

/// The rendered prompt of every stream: the set in order, then again with a
/// numbered suffix so no two streams read the same prompt.
fn prompt_tokens(
    set: &PromptSet,
    count: usize,
    family: ModelFamily,
    tokenizer: &Tokenizer,
) -> Result<Vec<Vec<atlas_core::TokenId>>, CliError> {
    let (set, raw) = (&set.prompts, &set.raw);
    let mut prompts = Vec::with_capacity(count);
    for slot in 0..count {
        let text = &set[slot % set.len()];
        let text = match slot / set.len() {
            0 => text.clone(),
            round => format!("{text} (variant {round})"),
        };
        if raw[slot % set.len()] {
            let ids = tokenizer.encode(&text).map_err(CliError::Tokenizer)?;
            prompts.push(
                ids.into_iter()
                    .map(|id| atlas_core::TokenId::new(u64::from(id)))
                    .collect(),
            );
            continue;
        }
        let mut conversation = Conversation::with_options(None, family.render_options());
        conversation.push_user(&text);
        prompts.push(conversation.prompt_tokens(tokenizer)?);
    }
    Ok(prompts)
}

/// Device bytes the rows of a batched step take beyond the state the runtime
/// reserves: a fixed part, the backend's own scratch among it, and a part per
/// stream for each row's buffers in the scratch pool.
const STEP_ACTIVATION_BYTES: u64 = 32 << 20;
const STREAM_ACTIVATION_BYTES: u64 = 8 << 20;

/// The single-stream budget with the KV store grown to hold `streams` states
/// as the runtime reserves them (one shared pool for a step's or a prompt
/// chunk's rows), and the activation reserve cut to what `streams` rows use.
/// Both come from the weight store.
pub(crate) fn budget(
    plan: &ModelPlan,
    rows: u64,
    streams: u64,
    base: Budget,
) -> Result<Budget, CliError> {
    let runtime = |source| CliError::Runtime(RuntimeError::Generation(Box::new(source)));
    let single = generation_state_bytes(plan, rows).map_err(runtime)?;
    let all = qwen4_streams_bytes(plan, streams.max(1), rows).map_err(runtime)?;
    let extra = all.saturating_sub(single);
    let activation_bytes = streams
        .checked_mul(STREAM_ACTIVATION_BYTES)
        .and_then(|bytes| bytes.checked_add(STEP_ACTIVATION_BYTES))
        .map_or(base.activation_bytes, |bytes| {
            bytes.min(base.activation_bytes)
        });
    let freed = base.activation_bytes - activation_bytes;
    let Some(device_weight_bytes) = (base.device_weight_bytes + freed).checked_sub(extra) else {
        return Err(CliError::NotEnoughMemory {
            what: DEVICE_MEMORY_FOR_STREAM_STATES,
            available: base.device_weight_bytes + freed,
            margin: extra,
        });
    };
    Ok(Budget {
        device_weight_bytes,
        activation_bytes,
        kv_cache_bytes: base.kv_cache_bytes + extra,
        ..base
    })
}

fn device_capacity(budget: Budget) -> Result<RuntimeDeviceCapacity, CliError> {
    RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(budget.device_weight_bytes),
        ActivationStoreCapacity::new(budget.activation_bytes),
    )
    .and_then(|partitions| {
        partitions.with_kv_caches(KvCacheStoreCapacity::new(budget.kv_cache_bytes))
    })
    .map_err(CliError::Capacity)
}

fn select(
    devices: &[DeviceInfo],
    backend: BackendKind,
    ordinal: u32,
) -> Result<DeviceInfo, CliError> {
    select_device(
        devices,
        DeviceSelection::Exact(DeviceId::new(backend, ordinal)),
    )
    .map_err(CliError::Backend)
}

/// Builds the runtime as chat does, loads every resident weight, then runs the batch.
fn drive<B: ModelBackend + SummationOrderBackend>(
    (checkpoint, plan): (CheckpointIndex, ModelPlan),
    budget: Budget,
    memory: B,
    inputs: &Inputs<'_>,
) -> Result<(), CliError> {
    let capacity = device_capacity(budget)?;
    let host = HostStoreCapacity::new(budget.host_bytes);
    let runtime = Runtime::new(plan, checkpoint, host, capacity, memory)
        .map_err(CliError::Runtime)?
        .with_prompt_chunk(budget.prompt_chunk_rows)
        .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
        .with_embedding_source(EmbeddingSource::CheckpointRow)
        .with_stage_synchronization(SYNCHRONIZATION);
    let arithmetic = arithmetic_of(inputs.args.precise);
    let summation = resolved_summation(
        arithmetic,
        summation_of(inputs.args.parallel_sum),
        runtime.plan().holds_packed_experts(),
    );
    let mut runtime = runtime
        .with_summation(summation)
        .map_err(CliError::Runtime)?
        .with_linear_arithmetic(arithmetic);
    runtime
        .preload_required_weights()
        .map_err(CliError::Runtime)?;
    if runtime.plan().holds_packed_experts() {
        match runtime.preload_routed_weights() {
            Ok(_) => {}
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
    }
    if let Some(drafting) = inputs.draft {
        capacity::check_draft(runtime.plan())?;
        runtime.enable_qwen4_draft().map_err(CliError::Runtime)?;
        if let Some(path) = &inputs.args.mtp_draft_vocab {
            let tokens = draft_vocab::load(path)?;
            let bytes = runtime
                .limit_qwen4_draft_vocabulary(&tokens)
                .map_err(CliError::Runtime)?;
            tracing::info!(tokens = tokens.len(), bytes, "draft vocabulary limited");
        }
        let (report, diverged) = mtp::run(&mut runtime, inputs, drafting)?;
        mtp::write(&inputs.args.output, &report)?;
        emit(&mtp::table(&report))?;
        return if diverged.is_empty() {
            Ok(())
        } else {
            Err(CliError::DraftDiverges { prompts: diverged })
        };
    }
    if inputs.args.pair_rows {
        let (report, diverged) = pair::run(&mut runtime, inputs)?;
        pair::write(&inputs.args.output, &report)?;
        emit(&pair::table(&report))?;
        return if diverged.is_empty() {
            Ok(())
        } else {
            Err(CliError::StreamsDiverge { streams: diverged })
        };
    }
    let (report, divergences) = streams_run::run(&mut runtime, inputs, budget.kv_cache_bytes)?;
    streams_run::write(&inputs.args.output, &report)?;
    for divergence in &divergences {
        eprintln!("{}", streams_alone::describe(divergence));
    }
    emit(&streams_run::table(&report))?;
    if divergences.is_empty() {
        Ok(())
    } else {
        Err(CliError::StreamsDiverge {
            streams: divergences.iter().map(|found| found.stream).collect(),
        })
    }
}

pub fn run(
    args: &BenchArgs,
    set: &PromptSet,
    family: ModelFamily,
    tokenizer: &Tokenizer,
    stop_token: u32,
    context_rows: u64,
) -> Result<(), CliError> {
    if args.mtp_draft && family != ModelFamily::Qwen4 {
        return Err(CliError::DraftUnavailable("a Qwen4 checkpoint"));
    }
    if args.mtp_draft && args.streams > 1 {
        return Err(CliError::DraftUnavailable("--streams 1"));
    }
    let draft = args.drafting()?;
    let count = if args.pair_rows || args.mtp_draft {
        set.prompts.len()
    } else {
        usize::try_from(args.streams).unwrap_or(usize::MAX)
    };
    let prompts = prompt_tokens(set, count, family, tokenizer)?;
    let loaded = family.load_plan(args.files(), args.numerics)?;
    let host_available = capacity::available_host_bytes()?;
    match args.backend {
        ChatBackend::Cpu => {
            let devices = CpuBackend::new()
                .enumerate_devices()
                .map_err(CliError::Backend)?;
            let device = select(&devices, CPU_BACKEND, args.select)?;
            let base = capacity::budget_with(
                &loaded.1,
                (context_rows, false),
                host_available,
                host_available,
                device.kind().memory_model(),
            )?;
            let budget = budget(&loaded.1, context_rows, args.streams, base)?;
            let budget = capacity::with_draft(
                &loaded.1,
                context_rows,
                budget,
                draft.map(|d| d.policy.depth),
            )?;
            let memory = ReferenceDeviceMemory::with_reported_capacity(
                budget.device_weight_bytes + budget.activation_bytes + budget.kv_cache_bytes,
            );
            let inputs = Inputs {
                args,
                draft,
                prompts,
                stop_token,
                context_rows,
                device_memory_bytes: 0,
                used_memory: &|| None,
            };
            drive(loaded, budget, memory, &inputs)
        }
        ChatBackend::Rocm => run_rocm(
            (args, draft),
            loaded,
            host_available,
            prompts,
            (stop_token, context_rows),
        ),
    }
}

#[cfg(feature = "rocm")]
fn run_rocm(
    (args, draft): (&BenchArgs, Option<Drafting>),
    loaded: (CheckpointIndex, ModelPlan),
    host_available: u64,
    prompts: Vec<Vec<atlas_core::TokenId>>,
    (stop_token, context_rows): (u32, u64),
) -> Result<(), CliError> {
    let devices = RocmBackend::new()
        .enumerate_devices()
        .map_err(CliError::Backend)?;
    let device = select(&devices, ROCM_BACKEND, args.select)?;
    let ordinal = args.select;
    let used_now = move || {
        let devices = RocmBackend::new().enumerate_devices().ok()?;
        select(&devices, ROCM_BACKEND, ordinal).ok()?.used_memory()
    };
    let device_memory_bytes = device.total_memory();
    let device_free = device
        .total_memory()
        .saturating_sub(device.used_memory().unwrap_or(0));
    // These runs keep every attention layer on the device; a refusal says so.
    let option = match (args.streams, args.mtp_draft) {
        (2.., _) => "--streams above 1",
        (_, true) => "--mtp-draft",
        _ => "--pair-rows",
    };
    let wanted = Wanted {
        context_rows,
        reuse: false,
        parking: None,
        arithmetic: arithmetic_of(args.precise),
        draft: draft.is_some(),
        layers: Layers::Without(option),
    };
    let machine = Machine {
        device_free,
        host_available,
        memory: device.kind().memory_model(),
    };
    let base = host_layers::device_budget(
        &loaded.1,
        wanted,
        machine,
        <RocmDeviceMemory as atlas_backend::DeviceMemoryBackend>::allocation_footprint,
    )?
    .budget;
    let could_hold = host_layers::could_hold_rows(&loaded.1, machine.memory);
    let refused = |error| host_layers::unavailable(could_hold, option, error);
    let budget = budget(&loaded.1, context_rows, args.streams, base).map_err(refused)?;
    let budget = capacity::with_draft(
        &loaded.1,
        context_rows,
        budget,
        draft.map(|d| d.policy.depth),
    )
    .map_err(refused)?;
    let budget = capacity::with_prompt_chunk(
        &loaded.1,
        (context_rows, args.streams),
        budget,
        arithmetic_of(args.precise),
        draft.is_some(),
    )?;
    let memory = RocmDeviceMemory::open(device).map_err(CliError::Backend)?;
    let inputs = Inputs {
        args,
        draft,
        prompts,
        stop_token,
        context_rows,
        device_memory_bytes,
        used_memory: &used_now,
    };
    // The load may still refuse what the budget let through.
    drive(loaded, budget, memory, &inputs).map_err(refused)
}

#[cfg(not(feature = "rocm"))]
fn run_rocm(
    _args: (&BenchArgs, Option<Drafting>),
    _loaded: (CheckpointIndex, ModelPlan),
    _host_available: u64,
    _prompts: Vec<Vec<atlas_core::TokenId>>,
    _stop: (u32, u64),
) -> Result<(), CliError> {
    Err(CliError::RocmFeatureDisabled)
}
