use std::{
    io::Read,
    net::TcpStream,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::Duration,
};

use atlas_core::TokenId;
use atlas_runtime::{RuntimeError, StreamToken};
use atlas_testkit::ok;
use serde_json::{Value, json};

use super::support::{
    IM_END, Reply, TestServer, VOCABULARY, WAIT, chat, dechunk, fake_service, model,
    open_stream_read, post, tiny_streams_service, write_checkpoint,
};
use crate::{
    chat::stream_set::StreamSet,
    error::CliError,
    serve::{
        ServeArgs, Service,
        worker::{Engine, JobLoop, Launch},
    },
};

const CONTEXT: u64 = 256;

fn tiny_server(root: &std::path::Path, streams: u64, queue: usize) -> TestServer {
    let path = root.to_path_buf();
    TestServer::start(move || tiny_streams_service(&path, CONTEXT, streams, queue))
}

fn content(reply: &Reply) -> String {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

fn token_ids(reply: &Reply) -> Value {
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()["atlas"]["token_ids"].clone()
}

/// The text of a streamed reply read to its end.
fn streamed_text((mut stream, mut bytes): (TcpStream, Vec<u8>)) -> String {
    ok(stream.read_to_end(&mut bytes));
    let split = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap_or(0);
    let body = String::from_utf8_lossy(&dechunk(&bytes[split + 4..])).into_owned();
    assert!(body.contains("data: [DONE]"), "{body}");
    body.split("data: ")
        .filter_map(|event| serde_json::from_str::<Value>(event.trim()).ok())
        .filter_map(|event| {
            event["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

/// Posts every body at once, each from its own thread; replies in order.
fn post_together(server: &TestServer, bodies: &[Value]) -> Vec<Reply> {
    let handles: Vec<_> = bodies
        .iter()
        .map(|body| {
            let (address, body) = (server.address, body.clone());
            thread::spawn(move || post(address, &body))
        })
        .collect();
    handles
        .into_iter()
        .map(|handle| ok(handle.join().map_err(|_| "client thread panicked")))
        .collect()
}

fn prompts() -> Vec<Value> {
    ["Hello there", "Tell me about rivers and lakes", "xyz"]
        .iter()
        .map(|text| chat(text, 12, false))
        .collect()
}

#[test]
fn concurrent_requests_on_two_streams_equal_the_one_stream_replies() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let alone: Vec<Value> = {
        let server = tiny_server(root.path(), 1, 4);
        prompts()
            .iter()
            .map(|body| token_ids(&post(server.address, body)))
            .collect()
    };
    let server = tiny_server(root.path(), 2, 4);
    let together = post_together(&server, &prompts());
    for (index, (reply, expected)) in together.iter().zip(&alone).enumerate() {
        assert_eq!(&token_ids(reply), expected, "request {index}");
        assert_eq!(reply.json()["atlas"]["reused_prompt_tokens"], 0);
    }
}

#[test]
fn prompts_read_inside_the_batched_step_give_the_one_stream_replies() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let long = "The quick brown fox jumps over the lazy dog while the river runs past the old mill";
    let bodies = [
        chat("Hello there", 24, false),
        chat(long, 12, false),
        chat("xyz", 30, false),
        chat("Tell me about rivers and lakes", 8, false),
    ];
    let alone: Vec<Value> = {
        let server = tiny_server(root.path(), 1, 8);
        bodies
            .iter()
            .map(|body| token_ids(&post(server.address, body)))
            .collect()
    };
    let joined = Arc::new(AtomicBool::new(false));
    let held = Arc::clone(&joined);
    let root_path = root.path().to_path_buf();
    let server = TestServer::start(move || recording_service(&root_path, 4, held));
    let together = post_together(&server, &bodies);
    for (index, (reply, expected)) in together.iter().zip(&alone).enumerate() {
        assert_eq!(&token_ids(reply), expected, "request {index}");
    }
    assert!(
        joined.load(Ordering::SeqCst),
        "no step carried a reading row"
    );
}

#[test]
fn a_request_alone_on_a_wider_server_equals_the_one_stream_reply() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let body = chat(
        "The quick brown fox jumps over the lazy dog while the river runs",
        12,
        false,
    );
    let expected = {
        let server = tiny_server(root.path(), 1, 4);
        token_ids(&post(server.address, &body))
    };
    let joined = Arc::new(AtomicBool::new(false));
    let held = Arc::clone(&joined);
    let root_path = root.path().to_path_buf();
    let server = TestServer::start(move || recording_service(&root_path, 3, held));
    assert_eq!(token_ids(&post(server.address, &body)), expected);
    assert!(
        !joined.load(Ordering::SeqCst),
        "a lone request joined a step"
    );
}

#[test]
fn reading_slots_join_only_when_they_outnumber_the_decoding_ones() {
    use crate::serve::streams::{MEASURED_JOIN, joins};
    assert!(!joins(1, 0, MEASURED_JOIN));
    assert!(!joins(8, 0, MEASURED_JOIN));
    assert!(!joins(16, 0, MEASURED_JOIN));
    assert!(!joins(12, 1, MEASURED_JOIN));
    assert!(joins(13, 1, MEASURED_JOIN));
    assert!(!joins(1, 0, (0, 0)));
    assert!(!joins(2, 0, (0, 0)));
    assert!(joins(1, 1, (0, 0)));
}

#[test]
fn a_read_beside_a_decoding_slot_takes_the_shared_chunk() {
    use crate::serve::streams::{SHARED_PROMPT_CHUNK_ROWS, read_rows};
    let shared = usize::try_from(SHARED_PROMPT_CHUNK_ROWS).unwrap_or(0);
    assert_eq!(read_rows(false, 256), 256);
    assert_eq!(read_rows(true, 256), shared);
    assert_eq!(read_rows(false, 4), 4);
    assert_eq!(read_rows(true, 4), 4);
    assert_eq!(read_rows(false, 0), 1);
    assert_eq!(read_rows(true, 0), 1);
}

#[test]
fn a_request_waiting_for_a_slot_runs_correctly_in_the_freed_one() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let (long, short) = (chat("a long one", 120, true), chat("short", 10, false));
    let (expected_long, expected_short) = {
        let server = tiny_server(root.path(), 1, 4);
        let long = streamed_text(open_stream_read(server.address, &long));
        assert!(!long.is_empty());
        (long, content(&post(server.address, &short)))
    };
    let server = tiny_server(root.path(), 2, 4);
    let first = open_stream_read(server.address, &long);
    let second = open_stream_read(server.address, &long);
    let third = post(server.address, &short);
    assert_eq!(content(&third), expected_short);
    assert_eq!(streamed_text(first), expected_long);
    assert_eq!(streamed_text(second), expected_long);
    let again = post(server.address, &short);
    assert_eq!(content(&again), expected_short);
}

#[test]
fn a_dropped_client_leaves_the_other_request_intact() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let kept = chat("keep reading", 60, true);
    let expected = {
        let server = tiny_server(root.path(), 1, 4);
        streamed_text(open_stream_read(server.address, &kept))
    };
    let server = tiny_server(root.path(), 2, 4);
    let dropped = open_stream_read(server.address, &chat("going away", 150, true));
    let reading = open_stream_read(server.address, &kept);
    drop(dropped);
    assert_eq!(streamed_text(reading), expected);
    let after = post(server.address, &chat("next", 4, false));
    assert_eq!(after.status, 200, "{}", after.body);
}

#[test]
fn a_seeded_request_samples_the_same_text_alone_or_beside_another() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let mut seeded = chat("Sample something", 16, false);
    seeded["temperature"] = json!(0.9);
    seeded["seed"] = json!(41);
    let alone = {
        let server = tiny_server(root.path(), 1, 4);
        token_ids(&post(server.address, &seeded))
    };
    let server = tiny_server(root.path(), 2, 4);
    let together = post_together(&server, &[chat("a neighbour", 16, false), seeded]);
    assert_eq!(token_ids(&together[1]), alone);
}

/// A real set that notes whether any step carried a row without logits.
struct Recording<'s> {
    inner: &'s mut dyn StreamSet,
    joined: Arc<AtomicBool>,
}

impl StreamSet for Recording<'_> {
    fn slots(&self) -> usize {
        self.inner.slots()
    }

    fn reset(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.inner.reset(slot)
    }

    fn read_prompt(&mut self, slot: usize, tokens: &[TokenId]) -> Result<(), RuntimeError> {
        self.inner.read_prompt(slot, tokens)
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<Option<Vec<f32>>>, RuntimeError> {
        if tokens.iter().any(|row| !row.logits) {
            self.joined.store(true, Ordering::SeqCst);
        }
        self.inner.step(tokens)
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        self.inner.rebuild()
    }
}

/// `tiny_streams_service` whose set is a `Recording` one.
fn recording_service(root: &std::path::Path, streams: u64, joined: Arc<AtomicBool>) -> Service {
    let checkpoint = root.to_path_buf();
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let target = crate::chat::build::Target {
            family: crate::model_family::ModelFamily::Qwen4,
            checkpoint: &checkpoint,
            backend: crate::chat::args::ChatBackend::Cpu,
            select: 0,
            numerics: crate::chat::args::ChatNumerics::F32,
            summation: atlas_core::Summation::Sequential,
            arithmetic: atlas_core::LinearArithmetic::Precise,
            context_rows: CONTEXT,
            reuse: false,
            draft: None,
        };
        crate::chat::build::run_streams_target(&target, streams, &mut |set, _| {
            let mut recording = Recording {
                inner: set,
                joined: Arc::clone(&joined),
            };
            jobs(Engine::Streams(&mut recording))
        })
    });
    Service {
        model: model("tiny-qwen4", CONTEXT),
        queue: 8,
        stop_token: IM_END,
        launch,
    }
}

/// A set whose steps wait until released, then end every request.
struct GatedSet {
    release: Arc<AtomicBool>,
    stepped: Sender<usize>,
}

impl StreamSet for GatedSet {
    fn slots(&self) -> usize {
        2
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompt(&mut self, _slot: usize, _tokens: &[TokenId]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<Option<Vec<f32>>>, RuntimeError> {
        thread::sleep(Duration::from_millis(5));
        let token = if self.release.load(Ordering::SeqCst) {
            IM_END
        } else {
            u32::from(b'a')
        };
        let _ = self
            .stepped
            .send(tokens.iter().filter(|row| row.logits).count());
        let mut logits = vec![0.0_f32; usize::try_from(VOCABULARY).unwrap_or(0)];
        logits[usize::try_from(token).unwrap_or(0)] = 1.0;
        Ok(tokens
            .iter()
            .map(|row| row.logits.then(|| logits.clone()))
            .collect())
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

fn gated_launch() -> (Launch, Arc<AtomicBool>, Receiver<usize>) {
    let release = Arc::new(AtomicBool::new(false));
    let (stepped, steps) = mpsc::channel();
    let held = Arc::clone(&release);
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let mut set = GatedSet {
            release: held,
            stepped,
        };
        jobs(Engine::Streams(&mut set))
    });
    (launch, release, steps)
}

#[test]
fn with_two_streams_and_a_queue_of_one_the_fourth_request_gets_429() {
    let (launch, release, steps) = gated_launch();
    let server = TestServer::start(move || fake_service(1, launch));
    let first = open_stream_read(server.address, &chat("one", 1000, true));
    // A reply's first bytes can arrive while its request is still queued; a step means it left the queue.
    ok(steps.recv_timeout(WAIT));
    let second = open_stream_read(server.address, &chat("two", 1000, true));
    while ok(steps.recv_timeout(WAIT)) < 2 {}
    let (replies, arrived) = mpsc::channel();
    for text in ["three", "four"] {
        let (address, replies) = (server.address, replies.clone());
        thread::spawn(move || replies.send(post(address, &chat(text, 4, false))));
    }
    let refused = ok(arrived.recv_timeout(WAIT));
    assert_eq!(refused.status, 429, "{}", refused.body);
    assert_eq!(refused.json()["error"]["code"], "queue_full");
    release.store(true, Ordering::SeqCst);
    let queued = ok(arrived.recv_timeout(WAIT));
    assert_eq!(queued.status, 200, "{}", queued.body);
    for stream in [first, second] {
        let text = streamed_text(stream);
        assert!(
            !text.is_empty() && text.bytes().all(|byte| byte == b'a'),
            "{text}"
        );
    }
}

#[test]
fn streams_above_one_refuse_a_deepseek_checkpoint_at_startup() {
    let root = ok(tempfile::tempdir());
    let config = json!({"model_type": "deepseek_v4"});
    ok(std::fs::write(
        root.path().join("config.json"),
        config.to_string(),
    ));
    let args = ServeArgs {
        checkpoint: root.path().to_path_buf(),
        backend: crate::chat::args::ChatBackend::Cpu,
        select: 0,
        numerics: crate::chat::args::ChatNumerics::F32,
        parallel_sum: false,
        precise: false,
        context: None,
        host: "127.0.0.1".to_owned(),
        port: 0,
        streams: 2,
        queue: 32,
        default_max_tokens: 16,
    };
    match crate::serve::run(&args) {
        Err(CliError::ServeStreamsUnsupported { family }) => {
            assert_eq!(family, "DeepSeek-V4-Flash");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
