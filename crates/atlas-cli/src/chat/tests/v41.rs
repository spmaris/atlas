//! The tiny DeepSeek-V4.1 checkpoint through the path chat, serve and bench
//! build their runtime with, against a runtime built by hand.

use atlas_backend::{ModelBackend, SummationOrderBackend};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, LinearArithmetic, Summation, TokenId};
use atlas_oracle::config::NumericsMode;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, TokenSelection,
};
use atlas_testkit::{
    deepseek_v41_chat_fixture::{
        END_OF_SENTENCE, TOKEN_CLASSES, chat_checkpoint, chat_checkpoint_with_classes,
    },
    deepseek_v41_engine_fixture::EngineTiny,
    ok,
};
use atlas_tokenizer::Tokenizer;
use clap::Parser;

use crate::{
    chat::{
        args::{ChatBackend, ChatNumerics},
        build::{self, Target},
        conversation::Conversation,
        session::{Session, Settings, TurnStats},
    },
    cli::Cli,
    error::CliError,
    model_family::ModelFamily,
};

pub(crate) const CONTEXT: u64 = 256;
const PROMPTS: [&str; 2] = ["Hi", "What does the second turn see of the first one?"];
const NEW_TOKENS: u64 = 12;

/// Token, bits of its logit and digest of all logits, per generated token.
pub(crate) type Steps = Vec<(u64, u32, Option<u64>)>;

fn steps(turn: &TurnStats) -> Steps {
    (turn.steps.iter())
        .map(|step| (step.token, step.selected_logit_bits, step.logits_digest))
        .collect()
}

pub(crate) fn tokenizer(tiny: &EngineTiny) -> Tokenizer {
    ok(Tokenizer::from_file(&tiny.root().join("tokenizer.json")))
}

/// The prompt tokens of one user message.
pub(crate) fn prompt(tokenizer: &Tokenizer, text: &str) -> Vec<TokenId> {
    let mut conversation =
        Conversation::with_options(None, ModelFamily::DeepSeekV41.render_options());
    conversation.push_user(text);
    ok(conversation.prompt_tokens(tokenizer))
}

/// A fresh generation of a runtime that nothing of this crate builds.
pub(crate) fn direct<B: ModelBackend + SummationOrderBackend>(
    tiny: &EngineTiny,
    mode: NumericsMode,
    memory: B,
    prompt: Vec<TokenId>,
    new_tokens: u64,
) -> Steps {
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 22),
    ));
    let runtime = ok(Runtime::new(
        tiny.plan(mode),
        tiny.index(),
        HostStoreCapacity::new(1 << 26),
        ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(1 << 24))),
        memory,
    ));
    let classes = ok(tokenizer(tiny).compressed_vocabulary());
    let mut runtime = ok(runtime.with_token_classes(classes.class_of_token().to_vec()));
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(1), prompt, new_tokens)
        .with_stop_token(TokenId::new(u64::from(END_OF_SENTENCE)))
        .with_logits_digests(true);
    (ok(runtime.generate(request)).steps().iter())
        .map(|step| {
            (
                step.selected_token().value(),
                step.selected_logit().to_bits(),
                step.logits_digest(),
            )
        })
        .collect()
}

pub(crate) fn cpu_memory() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::with_reported_capacity(1 << 28)
}

pub(crate) fn mode(numerics: ChatNumerics) -> NumericsMode {
    match numerics {
        ChatNumerics::F32 => NumericsMode::F32,
        ChatNumerics::Qat => NumericsMode::UpstreamQat,
    }
}

/// The turns of one chat over `PROMPTS`, and the prompt tokens of each turn.
fn chat(
    tiny: &EngineTiny,
    backend: ChatBackend,
    numerics: ChatNumerics,
    arithmetic: LinearArithmetic,
) -> Vec<(Vec<TokenId>, TurnStats)> {
    let family = ok(ModelFamily::detect(tiny.root()));
    let (tokenizer, stop_token) = ok(family.load_tokenizer(tiny.root()));
    assert_eq!(stop_token, END_OF_SENTENCE);
    let settings = Settings {
        system: None,
        prompt: None,
        max_new_tokens: NEW_TOKENS,
        stop_token,
        context_rows: CONTEXT,
        selection: TokenSelection::Greedy,
        logits_digests: true,
        render: family.render_options(),
    };
    let target = Target {
        family,
        checkpoint: tiny.root(),
        tokenizer: &tokenizer,
        backend,
        select: 0,
        numerics,
        summation: Summation::Sequential,
        arithmetic,
        context_rows: CONTEXT,
        reuse: true,
        draft: None,
    };
    let mut turns = Vec::new();
    ok(build::run_target(&target, &mut |generate, _, _, _| {
        let mut session = Session::new(&settings, &tokenizer);
        for text in PROMPTS {
            let mut sent = Vec::new();
            let mut watched =
                |request: GenerationRequest, sink: &mut dyn crate::chat::stream::TokenSink| {
                    sent = request.prompt().to_vec();
                    generate(request, sink)
                };
            let turn = match session.turn(&mut watched, text, &mut Vec::new()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            turns.push((sent, turn));
        }
        Ok(())
    }));
    turns
}

fn chat_equals_the_direct_runtime<B: ModelBackend + SummationOrderBackend>(
    backend: ChatBackend,
    open: fn() -> B,
) {
    let tiny = chat_checkpoint();
    let mut digests = Vec::new();
    for (numerics, arithmetic) in [
        (ChatNumerics::F32, LinearArithmetic::Precise),
        (ChatNumerics::Qat, LinearArithmetic::Precise),
        // The fast kernels are for int8 weights, which this model has none of.
        (ChatNumerics::Qat, LinearArithmetic::Fast),
    ] {
        let turns = chat(&tiny, backend, numerics, arithmetic);
        assert_eq!(turns.len(), PROMPTS.len());
        assert_eq!(turns[0].0, prompt(&tokenizer(&tiny), PROMPTS[0]));
        assert!(turns[1].1.reused_tokens > 0, "the second turn reuses none");
        for (sent, turn) in turns {
            let fresh = direct(&tiny, mode(numerics), open(), sent, NEW_TOKENS);
            assert!(!fresh.is_empty());
            assert_eq!(steps(&turn), fresh, "{numerics:?}");
            digests.push(fresh[0].2);
        }
    }
    assert_ne!(digests[0], digests[2], "the quantisers change nothing");
}

#[test]
fn a_chat_equals_the_direct_runtime() {
    chat_equals_the_direct_runtime(ChatBackend::Cpu, cpu_memory);
}

#[cfg(feature = "rocm")]
pub(crate) fn rocm_memory() -> atlas_backend_rocm::RocmDeviceMemory {
    use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
    use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};

    let devices = ok(RocmBackend::new().enumerate_devices());
    let first = DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, 0));
    ok(RocmDeviceMemory::open(ok(select_device(&devices, first))))
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_v41_chat_equals_the_direct_runtime() {
    chat_equals_the_direct_runtime(ChatBackend::Rocm, rocm_memory);
}

fn chat_error(tiny: &EngineTiny, extra: &[&str]) -> CliError {
    let root = tiny.root().to_string_lossy().into_owned();
    let mut arguments = vec!["atlas-cli", "chat", "--checkpoint", &root];
    arguments.extend(["--backend", "cpu", "--prompt", "hi"]);
    arguments.extend_from_slice(extra);
    let cli = match Cli::try_parse_from(arguments) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    match build::run(cli.chat_args()) {
        Ok(()) => panic!("{extra:?} was accepted"),
        Err(error) => error,
    }
}

#[test]
fn what_v41_cannot_do_is_refused() {
    let tiny = chat_checkpoint();
    assert!(matches!(
        chat_error(&tiny, &["--mtp-draft"]),
        CliError::DraftUnavailable(_)
    ));
    assert!(matches!(
        chat_error(&tiny, &["--context", "1048577"]),
        CliError::ContextBeyondModel { .. }
    ));
    let other = chat_checkpoint_with_classes(TOKEN_CLASSES - 1);
    match chat_error(&other, &[]) {
        CliError::TokenClassCount { tokenizer, plan } => {
            assert_eq!((tokenizer, plan), (TOKEN_CLASSES, TOKEN_CLASSES - 1));
        }
        error => panic!("unexpected {error:?}"),
    }
}
