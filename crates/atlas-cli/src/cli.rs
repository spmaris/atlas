use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

use atlas_backend::{
    BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceKind, DeviceSelection,
};
use atlas_backend_cpu::{CPU_BACKEND, CpuBackend};
#[cfg(feature = "rocm")]
use atlas_backend_rocm::RocmBackend;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use clap::{Parser, Subcommand, ValueEnum};

use crate::{
    bench::{self, BenchArgs, BenchCompareArgs},
    chat::{self, ChatArgs},
    error::CliError,
    gguf_model::{self, ModelFiles},
    logging::{LogLevel, resolved_log_level},
    plan,
    serve::{self, ServeArgs},
};

#[derive(Parser)]
#[command(
    name = "atlas-cli",
    version,
    about = "Atlas inference engine for DeepSeek-V4-Flash and Qwen4"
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
        /// GGUF file with the n-gram tables of a DeepSeek-V4.1 GGUF file, if
        /// they are not in one of its parts or another table is to be used.
        #[arg(long, value_name = "FILE")]
        ple: Option<PathBuf>,
    },
    Plan {
        #[arg(long)]
        checkpoint: PathBuf,
        /// GGUF file with the n-gram tables of a DeepSeek-V4.1 GGUF file, if
        /// they are not in one of its parts or another table is to be used.
        #[arg(long, value_name = "FILE")]
        ple: Option<PathBuf>,
        #[arg(long, value_enum)]
        model: ModelChoice,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Chat with a DeepSeek-V4-Flash or Qwen4 checkpoint.
    Chat(ChatArgs),
    /// Time a fixed prompt set and write a machine-readable report.
    Bench(BenchArgs),
    /// Compare two benchmark reports.
    BenchCompare(BenchCompareArgs),
    Serve(ServeArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendChoice {
    Cpu,
    Rocm,
    All,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ModelChoice {
    Synthetic,
    Deepseek,
    #[value(name = "deepseek-v41")]
    DeepseekV41,
    Qwen4,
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
        Command::InspectCheckpoint { checkpoint, ple } => {
            run_inspect_checkpoint(ModelFiles::new(&checkpoint, ple.as_ref()))
        }
        Command::Plan {
            checkpoint,
            ple,
            model,
            config,
        } => plan::run(
            ModelFiles::new(&checkpoint, ple.as_ref()),
            model,
            config.as_deref(),
        ),
        Command::Chat(args) => chat::run(&args),
        Command::Bench(args) => bench::run(&args),
        Command::BenchCompare(args) => bench::compare(&args),
        Command::Serve(args) => serve::run(&args),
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
    open_checkpoint_with_absent(path, |_| false)
}

/// [`open_checkpoint`] that accepts a missing shard holding only tensors
/// `may_be_absent` names.
pub(crate) fn open_checkpoint_with_absent(
    path: &Path,
    may_be_absent: impl Fn(&str) -> bool,
) -> Result<CheckpointIndex, CliError> {
    let source = if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.ends_with(".index.json"))
    {
        CheckpointSource::Manifest(path.to_path_buf())
    } else {
        CheckpointSource::SingleFile(path.to_path_buf())
    };
    match CheckpointIndex::open_with_absent(source, may_be_absent) {
        Ok(value) => Ok(value),
        Err(source) => Err(CliError::Checkpoint(source)),
    }
}

fn run_inspect_checkpoint(files: ModelFiles<'_>) -> Result<(), CliError> {
    if gguf_model::is_gguf(files.checkpoint) {
        return gguf_model::inspect(files);
    }
    let path = match files.without_tables() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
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

pub(crate) fn emit_line(line: &str) -> Result<(), CliError> {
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
