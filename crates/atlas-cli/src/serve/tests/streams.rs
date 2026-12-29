use std::{
    collections::VecDeque,
    io::Read,
    net::TcpStream,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread,
    time::{Duration, Instant},
};

use atlas_core::TokenId;
use atlas_runtime::{
    RuntimeError, StreamOutput, StreamToken, StreamWants, TokenSelection, select_next_token,
};
use atlas_testkit::ok;
use serde_json::{Value, json};

use super::support::{
    IM_END, Reply, TestServer, VOCABULARY, WAIT, chat, dechunk, fake_service, model,
    open_stream_read, post, tiny_streams_service, tokenizer, write_checkpoint,
};
use crate::{
    chat::stream_set::StreamSet,
    error::CliError,
    serve::{
        ServeArgs, Service,
        job::{Event, Job},
        streams::serve,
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
fn prompts_read_in_one_chunk_give_the_one_stream_replies() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let bodies: Vec<Value> = (0..4)
        .map(|index| {
            let text = "the river runs past the mill ".repeat(4);
            chat(&format!("{index} {text}"), 12 + index, false)
        })
        .collect();
    let alone: Vec<Value> = {
        let server = tiny_server(root.path(), 1, 8);
        bodies
            .iter()
            .map(|body| token_ids(&post(server.address, body)))
            .collect()
    };
    let calls = Calls::default();
    let held = calls.clone();
    let root_path = root.path().to_path_buf();
    let server = TestServer::start(move || recording_service(&root_path, 4, held));
    let together = post_together(&server, &bodies);
    for (index, (reply, expected)) in together.iter().zip(&alone).enumerate() {
        assert_eq!(&token_ids(reply), expected, "request {index}");
    }
    let calls = calls.taken();
    let joined = |call: &Call| matches!(call, Call::Read(reads) if reads.len() > 1);
    assert!(calls.iter().any(joined), "no chunk held two prompts");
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
    let calls = Calls::default();
    let held = calls.clone();
    let root_path = root.path().to_path_buf();
    let server = TestServer::start(move || recording_service(&root_path, 3, held));
    assert_eq!(token_ids(&post(server.address, &body)), expected);
    let calls = calls.taken();
    let whole = |call: &Call| matches!(call, Call::Read(reads) if reads.len() == 1);
    assert!(calls.first().is_some_and(whole), "{calls:?}");
    let alone = |call: &Call| matches!(call, Call::Step(1));
    assert!(calls[1..].iter().all(alone), "{calls:?}");
}

/// The calls of a four-slot loop whose inbox holds prompts of `rows` rows from
/// the start, and gets one of `later` during each read.
fn calls_with(rows: &[usize], later: &[usize]) -> Vec<Call> {
    let calls = Calls::default();
    let (inbox, jobs) = mpsc::channel();
    let mut replies = Vec::new();
    let mut waiting = VecDeque::new();
    for rows in rows.iter().chain(later) {
        let (events, reply) = tokio::sync::mpsc::unbounded_channel();
        waiting.push_back(Job {
            // A prompt's last token is not read but stepped.
            prompt: vec![TokenId::new(0); rows + 1],
            max_tokens: 60,
            selection: TokenSelection::Greedy,
            stops: Vec::new(),
            tools: false,
            thinking: false,
            events,
            submitted: Instant::now(),
        });
        replies.push(reply);
    }
    for job in waiting.drain(..rows.len()) {
        ok(inbox.send(job));
    }
    let mut set = CountingSet {
        calls: calls.clone(),
        inbox: (!waiting.is_empty()).then_some(inbox),
        waiting,
    };
    ok(serve(&jobs, &mut set, &tokenizer(), IM_END));
    for mut reply in replies {
        let mut finished = false;
        while let Ok(event) = reply.try_recv() {
            finished |= matches!(event, Event::Done(_));
        }
        assert!(finished, "a request got no reply");
    }
    calls.taken()
}

fn calls_for(rows: &[usize]) -> Vec<Call> {
    calls_with(rows, &[])
}

#[test]
fn decoding_slots_step_after_every_large_read() {
    let mut decoding = 0;
    let mut waits = false;
    for call in calls_for(&[300, 1500, 1500, 1500, 400]) {
        match call {
            Call::Read(reads) => {
                let rows: usize = reads.iter().map(|(_, rows)| rows).sum();
                assert!(rows <= if decoding > 0 { 256 } else { 512 }, "{rows} rows");
                assert!(!waits, "two reads without a step");
                waits = decoding > 0;
            }
            Call::Step(running) => (decoding, waits) = (running, false),
        }
    }
}

/// The reads of `calls_with` before the first step.
fn reads_before_a_step(rows: &[usize], later: &[usize]) -> Vec<Vec<(usize, usize)>> {
    calls_with(rows, later)
        .into_iter()
        .map_while(|call| match call {
            Call::Read(reads) => Some(reads),
            Call::Step(_) => None,
        })
        .collect()
}

#[test]
fn a_burst_gets_its_whole_chunks_before_the_first_prompt_is_in() {
    let whole = |slot: usize| vec![(slot, 512)];
    let mut expected: Vec<_> = (0..4).map(whole).collect();
    expected.push(vec![(0, 28), (1, 28)]);
    expected.push(vec![(2, 28), (3, 28)]);
    assert_eq!(reads_before_a_step(&[540; 4], &[]), expected);
    // Also when what is left of each is no short end.
    let mut expected: Vec<_> = (0..4).chain(0..4).map(whole).collect();
    expected.push((0..4).map(|slot| (slot, 76)).collect());
    assert_eq!(reads_before_a_step(&[1100; 4], &[]), expected);
}

#[test]
fn a_prompt_waits_only_until_the_others_have_caught_up() {
    // However much the others still hold, its end is next once they are even.
    assert_eq!(
        reads_before_a_step(&[540, 9000, 9000], &[]),
        [
            vec![(0, 512)],
            vec![(1, 512)],
            vec![(2, 512)],
            vec![(0, 28)]
        ]
    );
    assert_eq!(reads_before_a_step(&[20, 9000], &[]), [vec![(0, 20)]]);
    // Behind a long prompt a short one waits for a single chunk.
    assert_eq!(
        reads_before_a_step(&[9000, 20], &[]),
        [vec![(0, 512)], vec![(1, 20)]]
    );
}

#[test]
fn requests_that_keep_coming_do_not_hold_back_the_first() {
    // The second comes during the first read and still belongs to the burst.
    assert_eq!(
        reads_before_a_step(&[540], &[540; 7]),
        [vec![(0, 512)], vec![(1, 512)], vec![(0, 28), (1, 28)]]
    );
}

#[test]
fn a_burst_of_short_prompts_is_read_in_a_few_steps() {
    // 40 rows fit no second prompt of 40, and a step waits for two such reads.
    let reads: Vec<Call> = calls_for(&[40, 40, 40, 40]);
    assert!(
        matches!(
            reads.as_slice(),
            [
                Call::Read(_),
                Call::Read(_),
                Call::Step(2),
                Call::Read(_),
                Call::Read(_),
                Call::Step(4),
                ..
            ]
        ),
        "{reads:?}"
    );
    // Prompts of 20 rows go three to a read.
    let reads = calls_for(&[20, 20, 20, 20]);
    assert!(
        matches!(reads.as_slice(), [Call::Read(first), Call::Read(second), Call::Step(4), ..]
            if first.len() == 3 && second.len() == 1),
        "{reads:?}"
    );
}

#[test]
fn a_failed_read_fails_its_prompts_and_frees_their_slots() {
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let mut set = FailingRead { failed: false };
        jobs(Engine::Streams(&mut set))
    });
    let server = TestServer::start(move || fake_service(4, launch));
    let refused = post(server.address, &chat("one", 4, false));
    assert_eq!(refused.status, 500, "{}", refused.body);
    let after = post(server.address, &chat("two", 4, false));
    assert_eq!(after.status, 200, "{}", after.body);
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

/// A set in which greedy rows get the letter `a`, but the row of a prompt that
/// ends in `!` a logit no token can be picked from; notes what the rows want.
struct WantsSet {
    wants: Arc<Mutex<Vec<Vec<StreamWants>>>>,
    bad: [bool; 3],
}

impl StreamSet for WantsSet {
    fn slots(&self) -> usize {
        3
    }

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.bad[slot] = false;
        Ok(())
    }

    fn read_prompts(&mut self, reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        for (slot, tokens) in reads {
            self.bad[*slot] |= tokens.contains(&TokenId::new(u64::from(b'!')));
        }
        Ok(())
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        let wants = tokens.iter().map(|row| row.wants).collect();
        ok(self.wants.lock().map_err(|_| "a poisoned list")).push(wants);
        let mut all = Vec::new();
        for row in tokens {
            let mut logits = letter_logits();
            if self.bad[row.slot] {
                logits[7] = f32::NAN;
            }
            all.extend(outputs(std::slice::from_ref(row), &logits));
        }
        Ok(all)
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        panic!("the set was rebuilt");
    }
}

#[test]
fn only_sampled_rows_want_logits_and_a_bad_row_fails_alone() {
    let wants = Arc::new(Mutex::new(Vec::new()));
    let sampled = ok(atlas_runtime::SamplingConfig::new(0.5, None, None, 3));
    let (inbox, jobs) = mpsc::channel();
    let mut replies = Vec::new();
    for (text, selection) in [
        (&b"one."[..], TokenSelection::Greedy),
        (b"two!.", TokenSelection::Greedy),
        (b"six.", TokenSelection::Sample(sampled)),
    ] {
        let (events, reply) = tokio::sync::mpsc::unbounded_channel();
        ok(inbox.send(Job {
            prompt: text
                .iter()
                .map(|byte| TokenId::new(u64::from(*byte)))
                .collect(),
            max_tokens: 5,
            selection,
            stops: Vec::new(),
            tools: false,
            thinking: false,
            events,
            submitted: Instant::now(),
        }));
        replies.push(reply);
    }
    drop(inbox);
    let mut set = WantsSet {
        wants: Arc::clone(&wants),
        bad: [false; 3],
    };
    ok(serve(&jobs, &mut set, &tokenizer(), IM_END));
    let mut last = |index: usize| {
        let mut last = None;
        while let Ok(event) = replies[index].try_recv() {
            last = Some(event);
        }
        last
    };
    match last(0) {
        Some(Event::Done(finish)) => assert_eq!(finish.token_ids, [u64::from(b'a'); 5]),
        other => panic!("the greedy request ended with {other:?}"),
    }
    let expected = CliError::Generation(RuntimeError::NonFiniteLogit {
        vocabulary_index: 7,
        bits: f32::NAN.to_bits(),
    });
    match last(1) {
        Some(Event::Failed(chain)) => {
            assert_eq!(chain, crate::error_reporting::format_error_chain(&expected));
        }
        other => panic!("the bad request ended with {other:?}"),
    }
    match last(2) {
        Some(Event::Done(finish)) => assert_eq!(finish.completion_tokens, 5),
        other => panic!("the sampled request ended with {other:?}"),
    }
    let (token, logits) = (StreamWants::Token, StreamWants::Logits);
    let wants = ok(wants.lock().map_err(|_| "a poisoned list")).clone();
    assert!(
        wants.contains(&vec![token, token, logits]),
        "no step held all three: {wants:?}"
    );
    assert!(wants.contains(&vec![token, logits]), "{wants:?}");
}

/// One call the server made of its set.
#[derive(Clone, Debug)]
enum Call {
    /// `(slot, rows)` of each prompt in the chunk.
    Read(Vec<(usize, usize)>),
    /// Streams in the step.
    Step(usize),
}

/// The calls a set received, in order.
#[derive(Clone, Default)]
struct Calls(Arc<Mutex<Vec<Call>>>);

impl Calls {
    fn note(&self, call: Call) {
        ok(self.0.lock().map_err(|_| "a poisoned call list")).push(call);
    }

    fn note_read(&self, reads: &[(usize, &[TokenId])]) {
        let rows = reads.iter().map(|(slot, tokens)| (*slot, tokens.len()));
        self.note(Call::Read(rows.collect()));
    }

    fn taken(&self) -> Vec<Call> {
        std::mem::take(&mut *ok(self.0.lock().map_err(|_| "a poisoned call list")))
    }
}

/// A real set that notes its calls.
struct Recording<'s> {
    inner: &'s mut dyn StreamSet,
    calls: Calls,
}

impl StreamSet for Recording<'_> {
    fn slots(&self) -> usize {
        self.inner.slots()
    }

    fn prompt_chunk(&self) -> usize {
        self.inner.prompt_chunk()
    }

    fn reset(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.inner.reset(slot)
    }

    fn read_prompts(&mut self, reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        self.calls.note_read(reads);
        self.inner.read_prompts(reads)
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        self.calls.note(Call::Step(tokens.len()));
        self.inner.step(tokens)
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        self.inner.rebuild()
    }
}

/// What each row wants of the same `logits`.
fn outputs(tokens: &[StreamToken], logits: &[f32]) -> Vec<StreamOutput> {
    let output = |row: &StreamToken| match row.wants {
        StreamWants::Nothing => StreamOutput::Nothing,
        StreamWants::Token => StreamOutput::Token(select_next_token(logits)),
        StreamWants::Logits => StreamOutput::Logits(logits.to_vec()),
    };
    tokens.iter().map(output).collect()
}

/// Logits that choose the letter `a`.
fn letter_logits() -> Vec<f32> {
    let mut logits = vec![0.0_f32; usize::try_from(VOCABULARY).unwrap_or(0)];
    logits[usize::from(b'a')] = 1.0;
    logits
}

/// Four slots that compute nothing and note their calls. Each read lets one
/// more of the waiting requests come in.
struct CountingSet {
    calls: Calls,
    waiting: VecDeque<Job>,
    /// Closed with the last of them.
    inbox: Option<Sender<Job>>,
}

impl StreamSet for CountingSet {
    fn slots(&self) -> usize {
        4
    }

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompts(&mut self, reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        self.calls.note_read(reads);
        if let (Some(inbox), Some(job)) = (&self.inbox, self.waiting.pop_front()) {
            ok(inbox.send(job));
        }
        if self.waiting.is_empty() {
            self.inbox = None;
        }
        Ok(())
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        self.calls.note(Call::Step(tokens.len()));
        Ok(outputs(tokens, &letter_logits()))
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

/// A set whose first prompt read fails.
struct FailingRead {
    failed: bool,
}

impl StreamSet for FailingRead {
    fn slots(&self) -> usize {
        2
    }

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompts(&mut self, _reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        match std::mem::replace(&mut self.failed, true) {
            true => Ok(()),
            false => Err(RuntimeError::ForwardContract),
        }
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        Ok(outputs(tokens, &letter_logits()))
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

/// `tiny_streams_service` whose set is a `Recording` one.
fn recording_service(root: &std::path::Path, streams: u64, calls: Calls) -> Service {
    let checkpoint = root.to_path_buf();
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let target = crate::chat::build::Target {
            family: crate::model_family::ModelFamily::Qwen4,
            files: checkpoint.as_path().into(),
            tokenizer: &super::support::tokenizer(),
            backend: crate::chat::args::ChatBackend::Cpu,
            select: 0,
            numerics: crate::chat::args::ChatNumerics::F32,
            summation: atlas_core::Summation::Sequential,
            arithmetic: atlas_core::LinearArithmetic::Precise,
            context_rows: CONTEXT,
            reuse: false,
            parking_bytes: None,
            draft: None,
            host_layers: None,
        };
        crate::chat::build::run_streams_target(&target, streams, &mut |set, _| {
            let mut recording = Recording {
                inner: set,
                calls: calls.clone(),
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

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompts(&mut self, _reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        thread::sleep(Duration::from_millis(5));
        let token = if self.release.load(Ordering::SeqCst) {
            IM_END
        } else {
            u32::from(b'a')
        };
        let _ = self.stepped.send(tokens.len());
        let mut logits = vec![0.0_f32; usize::try_from(VOCABULARY).unwrap_or(0)];
        logits[usize::try_from(token).unwrap_or(0)] = 1.0;
        Ok(outputs(tokens, &logits))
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
        ple: None,
        backend: crate::chat::args::ChatBackend::Cpu,
        select: 0,
        numerics: crate::chat::args::ChatNumerics::F32,
        parallel_sum: false,
        precise: false,
        context: None,
        host: "127.0.0.1".to_owned(),
        port: 0,
        streams: 2,
        park_ram: None,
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
