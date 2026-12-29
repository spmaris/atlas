use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    path::Path,
    sync::{Arc, mpsc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use atlas_testkit::ok;
use atlas_tokenizer::Tokenizer;
use serde_json::{Value, json};

use crate::{
    error::CliError,
    model_family::ModelFamily,
    serve::{
        Service,
        routes::Model,
        serve_on,
        worker::{Engine, JobLoop, Launch},
    },
};

pub const WAIT: Duration = Duration::from_secs(120);
/// Byte tokens 0..=255, then the ChatML control tokens.
pub const VOCABULARY: u32 = 261;
pub const IM_END: u32 = 257;
const ADDED: [(u32, &str); 5] = [
    (256, "<|im_start|>"),
    (IM_END, "<|im_end|>"),
    (258, "<|endoftext|>"),
    (259, "<think>"),
    (260, "</think>"),
];

fn byte_alphabet() -> Vec<char> {
    let mut extra = 256_u32;
    (0..=255_u32)
        .map(|byte| {
            if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                char::from_u32(byte).unwrap_or('?')
            } else {
                let character = char::from_u32(extra).unwrap_or('?');
                extra += 1;
                character
            }
        })
        .collect()
}

/// A byte-level BPE without merges plus the ChatML control tokens.
pub fn tokenizer_json() -> Value {
    let vocab: BTreeMap<String, usize> = byte_alphabet()
        .iter()
        .enumerate()
        .map(|(byte, character)| (character.to_string(), byte))
        .collect();
    let added: Vec<Value> = ADDED
        .iter()
        .map(|(id, content)| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false},
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null,
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": false, "byte_fallback": false, "vocab": vocab, "merges": [],
        },
    })
}

/// The control tokens of tool calls, after the others.
pub const TOOL_CALL: u32 = 261;
pub const TOOL_CALL_END: u32 = 262;
pub const THINK: u32 = 259;
pub const THINK_END: u32 = 260;

/// As `tokenizer`, with the tool-call tags as special tokens.
pub fn tools_tokenizer() -> Tokenizer {
    let mut json = tokenizer_json();
    if let Some(added) = json["added_tokens"].as_array_mut() {
        for (id, content) in [(TOOL_CALL, "<tool_call>"), (TOOL_CALL_END, "</tool_call>")] {
            added.push(json!({"id": id, "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true}));
        }
    }
    ok(Tokenizer::from_json_bytes(json.to_string().as_bytes()))
}

pub fn tokenizer() -> Tokenizer {
    ok(Tokenizer::from_json_bytes(
        tokenizer_json().to_string().as_bytes(),
    ))
}

/// The tiny pseudo-random Qwen4 checkpoint with a ChatML tokenizer.
pub fn write_checkpoint(directory: &Path) {
    let mut config = atlas_testkit::qwen4_fixture::tiny_config_json();
    config["model_type"] = json!("qwen4_moe");
    config["text_config"]["vocab_size"] = json!(VOCABULARY);
    config["text_config"]["eos_token_id"] = json!(IM_END);
    ok(atlas_testkit::qwen4_fixture::write_qwen4_checkpoint(
        directory, &config,
    ));
    let compat = directory.join("tokenizer-compat");
    ok(std::fs::create_dir_all(&compat));
    ok(std::fs::write(
        compat.join("tokenizer.json"),
        tokenizer_json().to_string(),
    ));
}

pub fn model(id: &str, context_rows: u64) -> Model {
    Model {
        id: id.to_owned(),
        tokenizer: Arc::new(tokenizer()),
        render: ModelFamily::Qwen4.render_options(),
        context_rows,
        default_max_tokens: 8,
        created: 0,
    }
}

pub fn fake_service(queue: usize, launch: Launch) -> Service {
    Service {
        model: model("fake", 4096),
        queue,
        stop_token: IM_END,
        launch,
    }
}

/// A server on an ephemeral loopback port; dropping it shuts it down.
pub struct TestServer {
    pub address: SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<JoinHandle<Result<(), CliError>>>,
}

impl TestServer {
    pub fn start(make: impl FnOnce() -> Service + Send + 'static) -> Self {
        let listener = ok(TcpListener::bind("127.0.0.1:0"));
        let address = ok(listener.local_addr());
        let (shutdown, stopped) = tokio::sync::oneshot::channel::<()>();
        let (ready, readiness) = mpsc::channel();
        let thread = thread::spawn(move || {
            serve_on(
                listener,
                make(),
                move |_| {
                    let _ = ready.send(());
                },
                async move {
                    let _ = stopped.await;
                },
            )
        });
        if readiness.recv_timeout(WAIT).is_err() {
            let outcome = if thread.is_finished() {
                format!("{:?}", thread.join())
            } else {
                "timed out".to_owned()
            };
            panic!("server did not start: {outcome}");
        }
        Self {
            address,
            shutdown: Some(shutdown),
            thread: Some(thread),
        }
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        let Some(thread) = self.thread.take() else {
            return;
        };
        let deadline = Instant::now() + WAIT;
        while !thread.is_finished() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        if thread.is_finished() && !thread::panicking() {
            ok(ok(thread.join().map_err(|_| "server thread panicked")));
        }
    }
}

/// The real runtime on the CPU backend over the tiny checkpoint.
pub fn tiny_service(root: &Path, context_rows: u64) -> Service {
    tiny_streams_service(root, context_rows, 1, 4)
}

/// As `tiny_service`, decoding up to `streams` requests together.
pub fn tiny_streams_service(root: &Path, context_rows: u64, streams: u64, queue: usize) -> Service {
    tiny_service_with(root, context_rows, streams, queue, None)
}

/// As `tiny_service`, keeping `parking_bytes` of idle conversations.
pub fn tiny_parking_service(root: &Path, context_rows: u64, parking_bytes: u64) -> Service {
    tiny_service_with(root, context_rows, 1, 4, Some(parking_bytes))
}

fn tiny_service_with(
    root: &Path,
    context_rows: u64,
    streams: u64,
    queue: usize,
    parking_bytes: Option<u64>,
) -> Service {
    let checkpoint = root.to_path_buf();
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let target = crate::chat::build::Target {
            family: ModelFamily::Qwen4,
            files: checkpoint.as_path().into(),
            tokenizer: &tokenizer(),
            backend: crate::chat::args::ChatBackend::Cpu,
            select: 0,
            numerics: crate::chat::args::ChatNumerics::F32,
            summation: atlas_core::Summation::Sequential,
            arithmetic: atlas_core::LinearArithmetic::Precise,
            context_rows,
            reuse: streams == 1,
            parking_bytes,
            draft: None,
            host_layers: None,
        };
        if streams > 1 {
            return crate::chat::build::run_streams_target(&target, streams, &mut |set, _| {
                jobs(Engine::Streams(set))
            });
        }
        crate::chat::build::run_target(&target, &mut |generate, _, _, _| {
            jobs(Engine::Single(generate))
        })
    });
    Service {
        model: model("tiny-qwen4", context_rows),
        queue,
        stop_token: IM_END,
        launch,
    }
}

pub struct Reply {
    pub status: u16,
    pub body: String,
}

impl Reply {
    pub fn json(&self) -> Value {
        ok(serde_json::from_str(&self.body))
    }

    /// The `data:` payloads of an SSE body, in order.
    pub fn events(&self) -> Vec<String> {
        self.body
            .split("\n\n")
            .filter_map(|event| event.strip_prefix("data: "))
            .map(str::to_owned)
            .collect()
    }
}

fn send(address: SocketAddr, method: &str, path: &str, body: &str) -> TcpStream {
    let mut stream = ok(TcpStream::connect(address));
    ok(stream.set_read_timeout(Some(WAIT)));
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    ok(stream.write_all(request.as_bytes()));
    stream
}

pub fn dechunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(end) = body.windows(2).position(|pair| pair == b"\r\n") {
        let size_text = String::from_utf8_lossy(&body[..end]).trim().to_owned();
        let size = ok(usize::from_str_radix(&size_text, 16));
        if size == 0 {
            break;
        }
        let start = end + 2;
        out.extend_from_slice(&body[start..start + size]);
        body = &body[start + size + 2..];
    }
    out
}

pub fn request(address: SocketAddr, method: &str, path: &str, body: &str) -> Reply {
    let mut stream = send(address, method, path, body);
    let mut bytes = Vec::new();
    ok(stream.read_to_end(&mut bytes));
    let split = match bytes.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(value) => value,
        None => panic!("no header end in {:?}", String::from_utf8_lossy(&bytes)),
    };
    let head = String::from_utf8_lossy(&bytes[..split]).to_ascii_lowercase();
    let status = ok(head
        .split_whitespace()
        .nth(1)
        .unwrap_or_default()
        .parse::<u16>());
    let raw = &bytes[split + 4..];
    let body = if head.contains("transfer-encoding: chunked") {
        dechunk(raw)
    } else {
        raw.to_vec()
    };
    Reply {
        status,
        body: ok(String::from_utf8(body)),
    }
}

pub fn post(address: SocketAddr, body: &Value) -> Reply {
    request(address, "POST", "/v1/chat/completions", &body.to_string())
}

/// Sends a streaming request and returns once the first `data:` bytes arrived.
pub fn open_stream(address: SocketAddr, body: &Value) -> TcpStream {
    open_stream_read(address, body).0
}

/// As `open_stream`, with the bytes read so far.
pub fn open_stream_read(address: SocketAddr, body: &Value) -> (TcpStream, Vec<u8>) {
    let mut stream = send(address, "POST", "/v1/chat/completions", &body.to_string());
    let mut seen = Vec::new();
    let mut buffer = [0_u8; 1024];
    let deadline = Instant::now() + WAIT;
    while !seen.windows(5).any(|window| window == b"data:") {
        assert!(
            Instant::now() < deadline,
            "no stream data before the deadline"
        );
        let read = ok(stream.read(&mut buffer));
        assert!(
            read > 0,
            "stream closed early: {}",
            String::from_utf8_lossy(&seen)
        );
        seen.extend_from_slice(&buffer[..read]);
    }
    (stream, seen)
}

pub fn chat(content: &str, max_tokens: u64, stream: bool) -> Value {
    json!({
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": stream,
    })
}
