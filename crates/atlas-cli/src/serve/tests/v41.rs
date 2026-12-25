use atlas_testkit::{deepseek_v41_chat_fixture::chat_checkpoint, ok};
use clap::Parser;
use serde_json::json;

use super::support::{TestServer, chat, post};
use crate::{
    chat::{
        args::{ChatBackend, ChatNumerics},
        tests::v41::{CONTEXT, cpu_memory, direct, mode, prompt, tokenizer},
    },
    error::CliError,
    serve::{ServeArgs, service},
};

#[derive(Parser)]
struct Wrapper {
    #[command(flatten)]
    args: ServeArgs,
}

fn arguments(root: &std::path::Path, extra: &[&str]) -> ServeArgs {
    let root = root.to_string_lossy();
    let mut full = vec!["serve", "--checkpoint", &root, "--context", "256"];
    full.extend_from_slice(extra);
    match Wrapper::try_parse_from(full) {
        Ok(wrapper) => wrapper.args,
        Err(error) => panic!("{error}"),
    }
}

fn a_request_equals_the_direct_runtime(
    backend: ChatBackend,
    direct_tokens: impl Fn(ChatNumerics, &str) -> Vec<u64>,
    root: &std::path::Path,
) {
    let name = match backend {
        ChatBackend::Cpu => "cpu",
        ChatBackend::Rocm => "rocm",
    };
    for (numerics, option) in [(ChatNumerics::F32, "f32"), (ChatNumerics::Qat, "qat")] {
        let args = arguments(
            root,
            &["--backend", name, "--numerics", option, "--precise"],
        );
        assert_eq!(args.context, Some(CONTEXT));
        let server = TestServer::start(move || ok(service(&args)));
        let reply = post(server.address, &chat("Hello there", 8, false));
        assert_eq!(reply.status, 200, "{}", reply.body);
        assert_eq!(
            reply.json()["atlas"]["token_ids"],
            json!(direct_tokens(numerics, "Hello there"))
        );
        let image = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]}]});
        let refused = post(server.address, &image);
        assert_eq!(refused.status, 400, "{}", refused.body);
        assert_eq!(refused.json()["error"]["param"], "messages");
    }
}

#[test]
fn a_v41_request_equals_the_direct_runtime() {
    let tiny = chat_checkpoint();
    let tokens = |numerics, text: &str| {
        let prompt = prompt(&tokenizer(&tiny), text);
        let steps = direct(&tiny, mode(numerics), cpu_memory(), prompt, 8);
        steps.iter().map(|step| step.0).collect()
    };
    a_request_equals_the_direct_runtime(ChatBackend::Cpu, tokens, tiny.root());
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_v41_request_equals_the_direct_runtime() {
    use crate::chat::tests::v41::rocm_memory;

    let tiny = chat_checkpoint();
    let tokens = |numerics, text: &str| {
        let prompt = prompt(&tokenizer(&tiny), text);
        let steps = direct(&tiny, mode(numerics), rocm_memory(), prompt, 8);
        steps.iter().map(|step| step.0).collect()
    };
    a_request_equals_the_direct_runtime(ChatBackend::Rocm, tokens, tiny.root());
}

#[test]
fn v41_streams_are_refused() {
    let tiny = chat_checkpoint();
    let args = arguments(tiny.root(), &["--backend", "cpu", "--streams", "2"]);
    match service(&args).map(|_| ()) {
        Err(CliError::ServeStreamsUnsupported { family }) => {
            assert_eq!(family, "DeepSeek-V4.1-Flash");
        }
        other => panic!("unexpected {other:?}"),
    }
}
