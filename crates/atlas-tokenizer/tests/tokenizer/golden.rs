//! The fixture is produced by a generator script kept outside the repository.
//! Requires `ATLAS_DEEPSEEK_V4_ROOT`; never prints paths.

use std::{path::PathBuf, time::Instant};

use atlas_tokenizer::Tokenizer;
use serde::Deserialize;

use super::support::ok;

#[derive(Deserialize)]
struct EncodeCase {
    name: String,
    text: String,
    ids: Vec<u32>,
    decoded: String,
    decoded_skip_special: String,
}

#[derive(Deserialize)]
struct DecodeCase {
    name: String,
    ids: Vec<u32>,
    decoded: String,
    decoded_skip_special: String,
}

#[derive(Deserialize)]
struct Fixture {
    vocabulary_size: usize,
    encode_cases: Vec<EncodeCase>,
    decode_cases: Vec<DecodeCase>,
}

fn real_tokenizer_path() -> PathBuf {
    match std::env::var_os("ATLAS_DEEPSEEK_V4_ROOT") {
        Some(root) => PathBuf::from(root).join("tokenizer.json"),
        None => panic!("ATLAS_DEEPSEEK_V4_ROOT is not set"),
    }
}

fn load_fixture() -> Fixture {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/tokenizer/golden.json");
    let bytes = ok(std::fs::read(path));
    ok(serde_json::from_slice(&bytes))
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash tokenizer.json)"]
fn encode_matches_hugging_face() {
    let tokenizer = ok(Tokenizer::from_file(&real_tokenizer_path()));
    let fixture = load_fixture();
    assert_eq!(tokenizer.vocabulary_size(), fixture.vocabulary_size);
    let mut failures = Vec::new();
    for case in &fixture.encode_cases {
        let ids = ok(tokenizer.encode(&case.text));
        if ids != case.ids {
            failures.push(case.name.clone());
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} encode cases differ: {:?}",
        failures.len(),
        fixture.encode_cases.len(),
        failures
    );
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash tokenizer.json)"]
fn decode_matches_hugging_face() {
    let tokenizer = ok(Tokenizer::from_file(&real_tokenizer_path()));
    let fixture = load_fixture();
    let mut failures = Vec::new();
    for case in &fixture.encode_cases {
        let plain = ok(tokenizer.decode(&case.ids, false));
        let skipped = ok(tokenizer.decode(&case.ids, true));
        if plain != case.decoded || skipped != case.decoded_skip_special {
            failures.push(case.name.clone());
        }
    }
    for case in &fixture.decode_cases {
        let plain = ok(tokenizer.decode(&case.ids, false));
        let skipped = ok(tokenizer.decode(&case.ids, true));
        if plain != case.decoded || skipped != case.decoded_skip_special {
            failures.push(case.name.clone());
        }
    }
    assert!(failures.is_empty(), "decode cases differ: {failures:?}");
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash tokenizer.json)"]
fn streaming_decode_equals_whole_decode_on_real_ids() {
    use atlas_tokenizer::DecodeStream;
    let tokenizer = ok(Tokenizer::from_file(&real_tokenizer_path()));
    let fixture = load_fixture();
    for case in &fixture.decode_cases {
        for skip in [false, true] {
            let mut stream = DecodeStream::new(&tokenizer, skip);
            let mut joined = String::new();
            for &id in &case.ids {
                joined.push_str(&ok(stream.step(id)));
            }
            joined.push_str(&stream.finish());
            assert_eq!(
                joined,
                ok(tokenizer.decode(&case.ids, skip)),
                "{}",
                case.name
            );
        }
    }
}

/// Timing report, not a correctness check. Run with `--nocapture`.
#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT; prints timings"]
fn report_load_time_and_encode_throughput() {
    let started = Instant::now();
    let tokenizer = ok(Tokenizer::from_file(&real_tokenizer_path()));
    let load = started.elapsed();
    let fixture = load_fixture();
    let mut text = String::new();
    for case in &fixture.encode_cases {
        if case.name.starts_with("prose")
            || case.name.starts_with("code")
            || case.name.starts_with("long_prose")
            || case.name.starts_with("chat_prompt")
        {
            text.push_str(&case.text);
            text.push('\n');
        }
    }
    let started = Instant::now();
    let mut total_tokens = 0usize;
    let rounds = 20usize;
    for _ in 0..rounds {
        total_tokens += ok(tokenizer.encode(&text)).len();
    }
    let elapsed = started.elapsed().as_secs_f64();
    let megabytes = (text.len() * rounds) as f64 / 1.0e6;
    eprintln!(
        "load {:?}; encoded {:.2} MB, {} tokens in {:.3} s: {:.2} MB/s, {:.0} tokens/s",
        load,
        megabytes,
        total_tokens,
        elapsed,
        megabytes / elapsed,
        total_tokens as f64 / elapsed
    );
}
