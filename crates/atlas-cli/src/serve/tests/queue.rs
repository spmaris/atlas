use std::{
    io::Read,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, Instant},
};

use atlas_runtime::{GenerationControl, GenerationRequest, GenerationStopReason};
use atlas_testkit::ok;

use super::support::{TestServer, WAIT, chat, fake_service, open_stream, post};
use crate::{
    chat::{session::TurnStats, stream::TokenSink},
    serve::worker::{Engine, JobLoop, Launch},
};

/// Emits `a` every few milliseconds until released or told to stop.
struct Gate {
    release: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    started: Receiver<()>,
}

fn fake_launch() -> (Launch, Gate) {
    let release = Arc::new(AtomicBool::new(false));
    let stopped = Arc::new(AtomicBool::new(false));
    let (started_tx, started) = mpsc::channel();
    let (held_release, held_stopped) = (Arc::clone(&release), Arc::clone(&stopped));
    let launch: Launch = Box::new(move |jobs: &mut JobLoop<'_>| {
        let mut generate = |request: GenerationRequest, sink: &mut dyn TokenSink| {
            let _ = started_tx.send(());
            let deadline = Instant::now() + WAIT;
            let mut generated = 0_u64;
            let mut stop_reason = GenerationStopReason::TokenLimit;
            while !held_release.load(Ordering::SeqCst) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
                generated += 1;
                if sink.accept(u64::from(b'a')) == GenerationControl::Stop {
                    held_stopped.store(true, Ordering::SeqCst);
                    stop_reason = GenerationStopReason::Observer;
                    break;
                }
            }
            Ok(TurnStats {
                prompt_tokens: u64::try_from(request.prompt().len()).unwrap_or(0),
                reused_tokens: 0,
                generated_tokens: generated,
                stop_reason,
                prompt_nanoseconds: 0,
                total_nanoseconds: 0,
                steps: Vec::new(),
                generated_window: None,
            })
        };
        jobs(Engine::Single(&mut generate))
    });
    (
        launch,
        Gate {
            release,
            stopped,
            started,
        },
    )
}

fn read_all(mut stream: std::net::TcpStream) -> String {
    let mut bytes = Vec::new();
    ok(stream.read_to_end(&mut bytes));
    String::from_utf8_lossy(&bytes).into_owned()
}

#[test]
fn a_full_queue_answers_429() {
    let (launch, gate) = fake_launch();
    let server = TestServer::start(move || fake_service(1, launch));
    let running = open_stream(server.address, &chat("first", 1000, true));
    ok(gate.started.recv_timeout(WAIT));
    let waiting = open_stream(server.address, &chat("second", 1000, true));
    let refused = post(server.address, &chat("third", 4, false));
    assert_eq!(refused.status, 429, "{}", refused.body);
    assert_eq!(refused.json()["error"]["code"], "queue_full");
    gate.release.store(true, Ordering::SeqCst);
    for stream in [running, waiting] {
        let text = read_all(stream);
        assert!(text.contains("data: [DONE]"), "{text}");
    }
}

#[test]
fn a_dropped_stream_stops_the_generation() {
    let (launch, gate) = fake_launch();
    let server = TestServer::start(move || fake_service(2, launch));
    let stream = open_stream(server.address, &chat("cancel me", 1000, true));
    ok(gate.started.recv_timeout(WAIT));
    drop(stream);
    let deadline = Instant::now() + WAIT;
    while !gate.stopped.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "generation never saw the drop");
        thread::sleep(Duration::from_millis(5));
    }
    gate.release.store(true, Ordering::SeqCst);
    let reply = post(server.address, &chat("next", 4, false));
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(reply.json()["choices"][0]["finish_reason"], "length");
}
