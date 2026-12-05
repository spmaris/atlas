use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceKind, DeviceMemoryBackend,
    DeviceSelection,
};
use atlas_backend_cpu::{CPU_BACKEND, CpuBackend, ReferenceDeviceMemory};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::RocmBackend;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{HostStoreCapacity, Runtime, RuntimeDeviceCapacity};
use clap::{Parser, Subcommand, ValueEnum};

use crate::{
    bench::{self, BenchArgs, BenchCompareArgs},
    chat::{self, ChatArgs},
    error::CliError,
    logging::{LogLevel, resolved_log_level},
};

#[derive(Parser)]
#[command(
    name = "atlas-cli",
    version,
    about = "Atlas inference engine for DeepSeek-V4-Flash"
)]
pub struct Cli {
    /// Log verbosity on standard error; chat defaults to warn, other commands to info.
    #[arg(long, value_enum, global = true)]
    log_level: Option<LogLevel>,
    #[command(subcommand)]
    command: Command,
}

impl Cli {
    /// The filter the diagnostics subscriber starts with.
    pub(crate) fn log_filter(&self) -> &'static str {
        resolved_log_level(
            self.log_level,
            matches!(self.command, Command::Chat(_) | Command::Bench(_)),
        )
        .as_filter()
    }
}

#[cfg(test)]
impl Cli {
    pub(crate) fn chat_args(&self) -> &ChatArgs {
        match &self.command {
            Command::Chat(args) => args,
            _ => panic!("not a chat command"),
        }
    }
}

#[derive(Subcommand)]
enum Command {
    Devices {
        #[arg(long)]
        backend: Option<BackendChoice>,
        #[arg(long)]
        select: Option<String>,
    },
    InspectCheckpoint {
        #[arg(long)]
        checkpoint: PathBuf,
    },
    Plan {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long, value_enum)]
        model: ModelChoice,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Chat with a DeepSeek-V4-Flash checkpoint.
    Chat(ChatArgs),
    /// Time a fixed prompt set and write a machine-readable report.
    Bench(BenchArgs),
    /// Compare two benchmark reports.
    BenchCompare(BenchCompareArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendChoice {
    Cpu,
    Rocm,
    All,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModelChoice {
    Synthetic,
    Deepseek,
}

/// Parses the command line. `Ok(None)` means help or version was printed and
/// no command must run.
pub fn parse_arguments() -> Result<Option<Cli>, CliError> {
    match Cli::try_parse() {
        Ok(value) => Ok(Some(value)),
        Err(source)
            if matches!(
                source.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            ) =>
        {
            match source.print() {
                Ok(()) => Ok(None),
                Err(output) => Err(CliError::Output(output)),
            }
        }
        Err(source) => Err(CliError::Arguments(source)),
    }
}

pub fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Command::Devices { backend, select } => run_devices(backend, select),
        Command::InspectCheckpoint { checkpoint } => run_inspect_checkpoint(&checkpoint),
        Command::Plan {
            checkpoint,
            model,
            config,
        } => run_plan(&checkpoint, model, config.as_deref()),
        Command::Chat(args) => chat::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::BenchCompare(args) => bench::compare(&args),
    }
}

fn run_devices(choice: Option<BackendChoice>, selection: Option<String>) -> Result<(), CliError> {
    let chosen = match choice {
        Some(value) => value,
        None => {
            #[cfg(feature = "rocm")]
            {
                BackendChoice::Rocm
            }
            #[cfg(not(feature = "rocm"))]
            {
                BackendChoice::Cpu
            }
        }
    };
    let policy = match selection {
        Some(raw) => match parse_selection(&raw, chosen) {
            Ok(value) => Some(value),
            Err(error) => return Err(error),
        },
        None => None,
    };
    let mut devices = Vec::new();
    if matches!(chosen, BackendChoice::Cpu | BackendChoice::All) {
        let discovered = match CpuBackend::new().enumerate_devices() {
            Ok(value) => value,
            Err(source) => return Err(CliError::Backend(source)),
        };
        devices.extend(discovered);
    }
    if matches!(chosen, BackendChoice::Rocm | BackendChoice::All) {
        #[cfg(feature = "rocm")]
        {
            let discovered = match RocmBackend::new().enumerate_devices() {
                Ok(value) => value,
                Err(source) => return Err(CliError::Backend(source)),
            };
            devices.extend(discovered);
        }
        #[cfg(not(feature = "rocm"))]
        {
            return Err(CliError::RocmFeatureDisabled);
        }
    }
    for device in &devices {
        if let Err(error) = emit_device(device) {
            return Err(error);
        }
    }
    if let Some(policy) = policy {
        let selected = match atlas_backend::select_device(&devices, policy) {
            Ok(value) => value,
            Err(source) => return Err(CliError::Backend(source)),
        };
        if let Err(error) = emit_line(&format!(
            "selected backend={} ordinal={} name={}",
            selected.backend().name(),
            selected.ordinal(),
            selected.name()
        )) {
            return Err(error);
        }
    }
    Ok(())
}

fn emit_device(device: &DeviceInfo) -> Result<(), CliError> {
    let architecture = device.architecture().unwrap_or("-");
    let used = match device.used_memory() {
        Some(bytes) => bytes.to_string(),
        None => "-".to_owned(),
    };
    let kind = match device.kind() {
        DeviceKind::Cpu => "cpu",
        DeviceKind::Integrated => "integrated",
        DeviceKind::Discrete => "discrete",
    };
    emit_line(&format!(
        "device backend={} ordinal={} name={} architecture={} memory={} used={used} kind={kind}",
        device.backend().name(),
        device.ordinal(),
        device.name(),
        architecture,
        device.total_memory()
    ))
}

/// The ROCm backend identity; the ROCm crate is an optional dependency, so selection parsing
/// cannot name its constant when the feature is off.
const ROCM_BACKEND: BackendKind = BackendKind::new("rocm");

fn parse_selection(value: &str, choice: BackendChoice) -> Result<DeviceSelection, CliError> {
    if value == "automatic" {
        return Ok(DeviceSelection::Automatic);
    }
    if let Some((backend, ordinal)) = value.split_once(':') {
        let backend = match backend {
            "cpu" => CPU_BACKEND,
            "rocm" => ROCM_BACKEND,
            _ => {
                return Err(CliError::InvalidDeviceBackend {
                    value: backend.to_owned(),
                });
            }
        };
        return match ordinal.parse::<u32>() {
            Ok(value) => Ok(DeviceSelection::Exact(DeviceId::new(backend, value))),
            Err(source) => Err(CliError::InvalidSelection {
                value: value.to_owned(),
                source,
            }),
        };
    }
    match value.parse::<u32>() {
        Ok(_) if matches!(choice, BackendChoice::All) => Err(CliError::AmbiguousOrdinalSelection),
        Ok(ordinal) => {
            let backend = match choice {
                BackendChoice::Cpu => CPU_BACKEND,
                BackendChoice::Rocm => ROCM_BACKEND,
                BackendChoice::All => return Err(CliError::AmbiguousOrdinalSelection),
            };
            Ok(DeviceSelection::Exact(DeviceId::new(backend, ordinal)))
        }
        Err(source) => Err(CliError::InvalidSelection {
            value: value.to_owned(),
            source,
        }),
    }
}

pub(crate) fn open_checkpoint(path: &Path) -> Result<CheckpointIndex, CliError> {
    let source = if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".index.json"))
    {
        CheckpointSource::Manifest(path.to_path_buf())
    } else {
        CheckpointSource::SingleFile(path.to_path_buf())
    };
    match CheckpointIndex::open(source) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Checkpoint(source)),
    }
}

fn run_inspect_checkpoint(path: &Path) -> Result<(), CliError> {
    let index = match open_checkpoint(path) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = emit_line(&format!(
        "root={} shards={} tensors={}",
        index.root().display(),
        index.shards().len(),
        index.tensors().count()
    )) {
        return Err(error);
    }
    for tensor in index.tensors() {
        let range = tensor.location().absolute_range();
        if let Err(error) = emit_line(&format!(
            "{} shard={} range={}..{} dtype={:?} shape={:?}",
            tensor.name(),
            tensor.location().shard().value(),
            range.start,
            range.end,
            tensor.dtype(),
            tensor.shape()
        )) {
            return Err(error);
        }
    }
    Ok(())
}

fn run_plan(path: &Path, model: ModelChoice, config_path: Option<&Path>) -> Result<(), CliError> {
    match model {
        ModelChoice::Synthetic => {
            let index = match open_checkpoint(path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let config = match config_path {
                Some(path) => match read_config::<SyntheticMoeConfig>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => SyntheticMoeConfig::tiny(),
            };
            let plan = match SyntheticMoeAdapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            emit_runtime(inspection_runtime(plan, index))
        }
        ModelChoice::Deepseek => {
            let config = match config_path {
                Some(path) => match read_config::<DeepSeekV4FlashConfig>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => return Err(CliError::MissingDeepSeekConfig),
            };
            let index = match open_checkpoint(path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = match DeepSeekV4FlashAdapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            emit_runtime(inspection_runtime(plan, index))
        }
    }
}

/// Both tiers are given zero capacity and memory is the explicitly
/// non-physical reference backend, so inspecting a plan can never allocate
/// device memory or read a payload.
fn inspection_runtime(
    plan: atlas_core::ModelPlan,
    index: CheckpointIndex,
) -> Result<Runtime<ReferenceDeviceMemory>, atlas_runtime::RuntimeError> {
    let device_capacity = RuntimeDeviceCapacity::zero();
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(0),
        device_capacity,
        ReferenceDeviceMemory::new(),
    )
}

fn emit_runtime<B: DeviceMemoryBackend>(
    result: Result<Runtime<B>, atlas_runtime::RuntimeError>,
) -> Result<(), CliError> {
    let runtime = match result {
        Ok(value) => value,
        Err(source) => return Err(CliError::Runtime(source)),
    };
    let mut routed_operations = 0_usize;
    let mut routed_candidates = 0_usize;
    let mut max_active_total = 0_usize;
    let mut uniform_top_k = None;
    let mut top_k_varies = false;
    for operation in runtime.plan().operations() {
        if let Some(routed) = operation.routed_weight_groups() {
            routed_operations += 1;
            routed_candidates += routed.candidates().len();
            max_active_total += routed.max_active();
            match uniform_top_k {
                None => uniform_top_k = Some(routed.max_active()),
                Some(value) if value != routed.max_active() => top_k_varies = true,
                Some(_) => {}
            }
        }
    }
    let top_k_diagnostic = if top_k_varies {
        "varied".to_owned()
    } else {
        match uniform_top_k {
            Some(value) => value.to_string(),
            None => "none".to_owned(),
        }
    };
    let excluded_tensors: usize = runtime
        .plan()
        .exclusions()
        .iter()
        .map(atlas_core_exclusion_count)
        .sum();
    let exclusions = if runtime.plan().exclusions().is_empty() {
        "none".to_owned()
    } else {
        runtime
            .plan()
            .exclusions()
            .iter()
            .map(|exclusion| {
                format!(
                    "{}:{}:{}",
                    exclusion.namespace_prefix(),
                    exclusion.tensor_count(),
                    exclusion_reason_name(exclusion.reason())
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    emit_line(&format!(
        "plan={} tensors={} groups={} operations={} routed_operations={} routed_candidates={} routed_top_k={} max_active_total={} excluded_tensors={} exclusions={}",
        runtime.plan().name(),
        runtime.plan().tensors().count(),
        runtime.plan().weight_groups().count(),
        runtime.plan().operations().len(),
        routed_operations,
        routed_candidates,
        top_k_diagnostic,
        max_active_total,
        excluded_tensors,
        exclusions,
    ))
}

const fn atlas_core_exclusion_count(exclusion: &atlas_core::PlanExclusion) -> usize {
    exclusion.tensor_count()
}

const fn exclusion_reason_name(reason: atlas_core::PlanExclusionReason) -> &'static str {
    match reason {
        atlas_core::PlanExclusionReason::UnsupportedExecutionScope => "unsupported-execution-scope",
    }
}

pub(crate) fn read_config<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, CliError> {
    let bytes = match fs::read(path) {
        Ok(value) => value,
        Err(source) => {
            return Err(CliError::ConfigIo {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    match serde_json::from_slice(&bytes) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::ConfigJson {
            path: path.to_path_buf(),
            source,
        }),
    }
}

fn emit_line(line: &str) -> Result<(), CliError> {
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    if let Err(source) = output.write_all(line.as_bytes()) {
        return Err(CliError::Output(source));
    }
    match output.write_all(b"\n") {
        Ok(()) => Ok(()),
        Err(source) => Err(CliError::Output(source)),
    }
}
