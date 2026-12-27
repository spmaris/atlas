//! `serve --park-ram`: clients that take turns on one stream.

use atlas_testkit::ok;
use clap::Parser;
use serde_json::{Value, json};

use super::support::{TestServer, post, tiny_parking_service, tiny_service, write_checkpoint};
use crate::{
    error::CliError,
    serve::{ServeArgs, run, service},
};

#[derive(Parser)]
struct Wrapper {
    #[command(flatten)]
    args: ServeArgs,
}

fn arguments(root: &std::path::Path, extra: &[&str]) -> ServeArgs {
    let root = root.to_string_lossy();
    let mut full = vec!["serve", "--checkpoint", &root, "--backend", "cpu"];
    full.extend_from_slice(extra);
    match Wrapper::try_parse_from(full) {
        Ok(wrapper) => wrapper.args,
        Err(error) => panic!("{error}"),
    }
}

/// One client's messages so far.
struct Client(Vec<Value>);

impl Client {
    /// Asks `question` and keeps the reply; the reply body.
    fn ask(&mut self, server: &TestServer, question: &str) -> Value {
        self.0.push(json!({"role": "user", "content": question}));
        let body = json!({"messages": self.0, "max_tokens": 4});
        let reply = post(server.address, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        let reply = reply.json();
        let text = reply["choices"][0]["message"]["content"].clone();
        self.0.push(json!({"role": "assistant", "content": text}));
        reply
    }
}

fn reused(reply: &Value) -> u64 {
    reply["atlas"]["reused_prompt_tokens"].as_u64().unwrap_or(0)
}

const QUESTIONS: [(usize, &str); 6] = [
    (0, "Tell me a story"),
    (1, "Sort these numbers"),
    (0, "And then?"),
    (2, "What is a crab?"),
    (1, "Now backwards"),
    (0, "The end?"),
];

#[test]
fn clients_taking_turns_get_the_replies_of_a_server_of_their_own() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let start = |parking: bool| {
        let root = root.path().to_path_buf();
        TestServer::start(move || match parking {
            true => tiny_parking_service(&root, 256, 1 << 30),
            false => tiny_service(&root, 256),
        })
    };
    let (parking, plain) = (start(true), start(false));
    let own = [start(false), start(false), start(false)];
    let client = || Client(Vec::new());
    let mut shared = [client(), client(), client()];
    let mut alone = [client(), client(), client()];
    let mut switching = [client(), client(), client()];
    for (turn, (who, question)) in QUESTIONS.into_iter().enumerate() {
        let got = shared[who].ask(&parking, question);
        let want = alone[who].ask(&own[who], question);
        assert_eq!(got["atlas"]["token_ids"], want["atlas"]["token_ids"]);
        assert_eq!(reused(&got), reused(&want), "turn {turn}");
        assert_eq!(reused(&got) > 0, [2, 4, 5].contains(&turn), "turn {turn}");
        // Without the option a server forgets every client but the last.
        let without = switching[who].ask(&plain, question);
        assert_eq!(reused(&without), 0, "turn {turn}");
    }
}

#[test]
fn parking_is_off_unless_asked_for_and_needs_a_size() {
    let root = std::path::Path::new("model");
    assert_eq!(arguments(root, &[]).park_ram, None);
    assert_eq!(arguments(root, &["--park-ram", "24"]).park_ram, Some(24));
    let zero = [
        "serve",
        "--checkpoint",
        "m",
        "--backend",
        "cpu",
        "--park-ram",
        "0",
    ];
    assert!(Wrapper::try_parse_from(zero).is_err());
}

#[test]
fn parking_is_refused_where_nothing_could_be_parked() {
    let root = ok(tempfile::tempdir());
    write_checkpoint(root.path());
    let refused = |extra: &[&str]| match service(&arguments(root.path(), extra)) {
        Err(error) => error,
        Ok(_) => panic!("the service was built"),
    };
    assert!(matches!(
        refused(&["--park-ram", "1", "--streams", "2"]),
        CliError::ParkingUnavailable("--streams 1")
    ));
    // How much RAM is free shows only when the model is loaded.
    let args = arguments(root.path(), &["--port", "0", "--park-ram", "1048576"]);
    match run(&args) {
        Err(CliError::ParkingDoesNotFit { .. }) => {}
        other => panic!("expected the parking refusal, got {other:?}"),
    }
    assert!(matches!(
        refused(&["--park-ram", "18446744073709551615"]),
        CliError::BudgetOverflow { .. }
    ));
    let config = json!({"model_type": "deepseek_v4"}).to_string();
    ok(std::fs::write(root.path().join("config.json"), config));
    assert!(matches!(
        refused(&["--park-ram", "1"]),
        CliError::ParkingUnavailable("a Qwen4 checkpoint")
    ));
}
