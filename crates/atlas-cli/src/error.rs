use std::{io, num::ParseIntError, path::PathBuf};

use thiserror::Error;

/// What `CliError::NotEnoughMemory` is short of where that is device memory.
pub const DEVICE_MEMORY: &str = "device memory";
pub const DEVICE_MEMORY_FOR_FAST_ATTENTION: &str = "device memory for fast attention";
pub const DEVICE_MEMORY_FOR_DRAFTING: &str = "device memory for drafting";
pub const DEVICE_MEMORY_FOR_STREAM_STATES: &str = "device memory for the stream states";
/// Every one of them.
pub const DEVICE_SHORTAGES: [&str; 4] = [
    DEVICE_MEMORY,
    DEVICE_MEMORY_FOR_FAST_ATTENTION,
    DEVICE_MEMORY_FOR_DRAFTING,
    DEVICE_MEMORY_FOR_STREAM_STATES,
];

#[derive(Debug, Error)]
pub enum CliError {
    #[error("invalid command arguments")]
    Arguments(#[source] clap::Error),
    #[error("checkpoint operation failed")]
    Checkpoint(#[source] atlas_checkpoint::CheckpointError),
    #[error("model adapter failed")]
    Model(#[source] atlas_models::ModelError),
    #[error("runtime composition failed")]
    Runtime(#[source] atlas_runtime::RuntimeError),
    #[error("backend operation failed")]
    Backend(#[source] atlas_backend::BackendError),
    #[cfg(not(feature = "rocm"))]
    #[error("ROCm support was not compiled into this binary")]
    RocmFeatureDisabled,
    #[error("device selection {value} is neither 'automatic' nor an ordinal")]
    InvalidSelection {
        value: String,
        #[source]
        source: ParseIntError,
    },
    #[error(
        "device ordinal selection for --backend all requires a backend-qualified device identity such as rocm:0"
    )]
    AmbiguousOrdinalSelection,
    #[error("unknown device backend {value}; expected cpu or rocm")]
    InvalidDeviceBackend { value: String },
    #[error("DeepSeek planning requires --config with the model config.json path")]
    MissingDeepSeekConfig,
    #[error("Qwen4 planning requires --config with the model config.json path")]
    MissingQwen4Config,
    #[error("failed to read model config {path}")]
    ConfigIo {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to parse model config {path}")]
    ConfigJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("{path} does not belong to a supported model family (model_type {model_type:?})")]
    UnknownModelFamily {
        path: PathBuf,
        model_type: Option<String>,
    },
    #[error(
        "the tokenizer has {tokenizer} token classes, the plan's n-gram tables are hashed over {plan}"
    )]
    TokenClassCount { tokenizer: u32, plan: u32 },
    #[error(
        "tokenizer.json gives token {token} another n-gram class than the GGUF file; it belongs to another model"
    )]
    GgufTokenClasses { token: usize },
    #[error(
        "--ple {path} names a separate n-gram table file, which only DeepSeek-V4.1 GGUF files have"
    )]
    SeparateTableUnsupported { path: PathBuf },
    #[error(
        "--ple {path} holds no tensor of the n-gram tables ({tensor}); give the table file published with the model"
    )]
    NotATableFile { path: PathBuf, tensor: &'static str },
    #[error(
        "GGUF file {path} has architecture {architecture:?}; Atlas runs only deepseek4 and deepseek41 from GGUF"
    )]
    UnsupportedGgufArchitecture {
        path: PathBuf,
        architecture: Option<String>,
    },
    #[error(
        "{path} is missing: a GGUF file only names its pre-tokenizer, so the model's own tokenizer.json must lie beside it"
    )]
    MissingGgufTokenizer { path: PathBuf },
    #[error("--numerics qat is defined only for DeepSeek checkpoints, not {model}")]
    QatUnsupported { model: &'static str },
    #[error("chat template could not render the conversation")]
    ChatTemplate(#[source] atlas_tokenizer::ChatTemplateError),
    #[error("tokenizer failed")]
    Tokenizer(#[source] atlas_tokenizer::TokenizerError),
    #[error("generated token id {id} does not fit the tokenizer's 32-bit ids")]
    TokenIdOutOfRange { id: u64 },
    #[error("the tokenizer has no end-of-sentence token")]
    MissingStopToken,
    #[error("sampling parameters are invalid")]
    Sampling(#[source] atlas_runtime::SamplingError),
    #[error("--seed needs --temperature, --top-k or --top-p; without them the chat is greedy")]
    SeedWithoutSampling,
    #[error("generation failed")]
    Generation(#[source] atlas_runtime::RuntimeError),
    #[error("reading chat input failed")]
    Input(#[source] io::Error),
    #[error("the conversation needs {needed} KV rows but a chat holds {available}")]
    ContextTooLong { needed: u64, available: u64 },
    #[error("{quantity} overflows the 64-bit range")]
    BudgetOverflow { quantity: &'static str },
    #[error("not enough {what}: {available} bytes available, {margin} bytes must stay reserved")]
    NotEnoughMemory {
        what: &'static str,
        available: u64,
        margin: u64,
    },
    #[error(
        "the 4-bit expert pack needs {required} bytes of device memory for all experts, but only {available} bytes are available for weights next to the sequence state (a smaller --context leaves more)"
    )]
    ResidentExpertsDoNotFit { required: u64, available: u64 },
    #[error(
        "a context of {rows} rows needs {state_bytes} bytes of sequence state, more than the {available} bytes of device memory left after activations and the safety margin (pass a smaller --context)"
    )]
    ContextDoesNotFit {
        rows: u64,
        state_bytes: u64,
        available: u64,
    },
    #[error(
        "the attention layers kept in host memory need {rows_bytes} bytes and --park-ram asks for {parking_bytes} bytes, but {available} bytes of host memory are available and {reserved} of them must be kept back (pass a smaller --context or a smaller --park-ram)"
    )]
    HostLayersDoNotFit {
        rows_bytes: u64,
        parking_bytes: u64,
        available: u64,
        reserved: u64,
    },
    #[error("{refusal}; attention layers in host memory are not available with {option}")]
    HostLayersUnavailable {
        option: &'static str,
        refusal: Box<CliError>,
    },
    #[error(
        "{bytes} bytes of pinned host memory for attention layers could not be reserved, with {available} bytes of host memory available at the start (pass a smaller --context)"
    )]
    HostRowsNotReserved {
        bytes: u64,
        available: u64,
        #[source]
        source: Box<atlas_runtime::RuntimeError>,
    },
    #[error("--host-attention-layers needs {0}")]
    HostLayersOption(&'static str),
    #[error("--context {requested} exceeds the {limit} positions the model supports")]
    ContextBeyondModel { requested: u64, limit: u64 },
    #[error("available host memory could not be read from /proc/meminfo")]
    HostMemoryUnknown,
    #[error("quantized numerics policy is invalid")]
    Numerics(#[source] atlas_core::NumericsPolicyError),
    #[error("runtime device capacity is invalid")]
    Capacity(#[source] atlas_runtime::RuntimeDeviceCapacityError),
    #[error("terminal operation failed")]
    Terminal(#[source] io::Error),
    #[error("CLI output failed")]
    Output(#[source] io::Error),
    #[error("failed to write benchmark report {path}")]
    ReportWrite {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to serialise the benchmark report")]
    ReportSerialize(#[source] serde_json::Error),
    #[error("failed to read benchmark report {path}")]
    ReportRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to parse benchmark report {path}")]
    ReportParse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("failed to read prompt file {path}")]
    PromptFileRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to read draft vocabulary file {path}")]
    DraftVocabularyRead {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("line {line} of draft vocabulary file {path} is not a token id")]
    DraftVocabularyParse {
        path: PathBuf,
        line: usize,
        #[source]
        source: std::num::ParseIntError,
    },
    #[error("the prompt set {source_name} holds no prompt")]
    EmptyPromptSet { source_name: String },
    #[error("reports use different schema versions: base {base}, new {new}")]
    ReportSchemaMismatch { base: u32, new: u32 },
    #[error("reports hold different run counts: base {base}, new {new}")]
    ReportRunCountMismatch { base: usize, new: usize },
    #[error("generated tokens differ in runs {runs:?}")]
    TokensDiffer { runs: Vec<usize> },
    #[error("streams {streams:?} diverged from their alone runs")]
    StreamsDiverge { streams: Vec<usize> },
    #[error("could not bind {address}")]
    ServeBind {
        address: String,
        #[source]
        source: io::Error,
    },
    #[error("the HTTP server failed")]
    ServeIo(#[source] io::Error),
    #[error("the model thread could not start")]
    ServeThread(#[source] io::Error),
    #[error("the model thread stopped unexpectedly")]
    ServeWorkerStopped,
    #[error(
        "--mtp-tau and --mtp-p-min are thresholds of the fixed draft policy; drop them or use --draft-policy fixed instead of adaptive"
    )]
    DraftThresholdsWithAdaptive,
    #[error("--mtp-draft needs {0}")]
    DraftUnavailable(&'static str),
    #[error("drafting generation differs from plain generation in prompts {prompts:?}")]
    DraftDiverges { prompts: Vec<usize> },
    #[error("--transient-check needs the logits digests, but --no-logits-digest is set")]
    TransientCheckNeedsDigests,
    #[error("--transient-check needs {0}")]
    TransientCheckUnavailable(&'static str),
    #[error("failed to parse prompt file {path}")]
    PromptFileParse {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("raw prompts need --mtp-draft, --pair-rows or --streams")]
    RawPromptsUnsupported,
    #[error("--streams above 1 needs a Qwen4 checkpoint, but this one is {family}")]
    ServeStreamsUnsupported { family: &'static str },
    #[error("--park-ram needs {0}")]
    ParkingUnavailable(&'static str),
    #[error(
        "--park-ram asks for {wanted} bytes of host memory, but only {available} are free beside the {reserved} the server itself needs (pass a smaller --park-ram)"
    )]
    ParkingDoesNotFit {
        wanted: u64,
        available: u64,
        reserved: u64,
    },
    #[error("bench {option} needs a Qwen4 checkpoint, but this one is {family}")]
    BenchModeUnsupported {
        option: &'static str,
        family: &'static str,
    },
}
