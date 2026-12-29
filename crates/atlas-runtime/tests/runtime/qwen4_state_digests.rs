//! Qwen4 tokens and logits on the tiny models, pinned as one digest per run, the
//! same for both arithmetics and every prompt chunk: a
//! change to how the attention state is stored must leave every one of them. The
//! constants were taken from ad68929, where keys, values and pooled indexer keys
//! were F32, by running this file there.
//!
//! The tiny indexer pools 4 keys a group and keeps 2 groups, so the lengths sit
//! around a group and around the 11th position, where selection begins.

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ExecutionTraceId, LinearArithmetic, TokenId};
use atlas_runtime::{
    GenerationOutcome, GenerationRequest, qwen4_attention_layer_count, select_next_token,
};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::tiny_config_json;

use super::qwen4_draft_cases::{DraftFixture, draft_fixture};
use super::qwen4_synthetic::{BIG, Fixture, Rt, fixture, packed_fixture, runtime};

const ARITHMETIC: [LinearArithmetic; 2] = [LinearArithmetic::Precise, LinearArithmetic::Fast];
const CHUNKS: [u64; 3] = [1, 8, 64];
const LENGTHS: [usize; 12] = [1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 41, 70];
const TURN_LENGTHS: [usize; 6] = [5, 8, 11, 12, 13, 41];
const NEW_TOKENS: u64 = 6;
const ROWS: u64 = 128;
const VOCABULARY: u64 = 15;

/// FNV-1a over 64-bit words.
struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn word(&mut self, word: u64) {
        for byte in word.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// The tokens, every step's logits and the prompt tokens reused.
    fn outcome(&mut self, outcome: &GenerationOutcome) {
        self.word(outcome.reused_prompt_tokens());
        for token in outcome.tokens() {
            self.word(token.value());
        }
        for step in outcome.steps() {
            let logits = step.logits_digest().expect("a logits digest");
            self.word(logits);
        }
    }
}

fn prompt(seed: u64, length: usize) -> Vec<u64> {
    (0..length as u64)
        .map(|at| (seed * 7 + at * 5 + 3) % VOCABULARY)
        .collect()
}

fn generate(rt: &mut Rt, ids: &[u64], tau: Option<f32>) -> GenerationOutcome {
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(0),
        ids.iter().map(|id| TokenId::new(*id)).collect(),
        NEW_TOKENS,
    )
    .with_logits_digests(true);
    let request = match tau {
        Some(tau) => request.with_draft(tau),
        None => request,
    };
    ok(rt.generate(request))
}

/// Where the pinned rows of a run's states come from: `layers` attention layers
/// keep theirs in host memory, reserved for `ROWS` rows at the start when
/// `reserved`.
#[derive(Clone, Copy)]
struct Host {
    layers: u64,
    reserved: bool,
}

const ON_DEVICE: Host = Host {
    layers: 0,
    reserved: false,
};

fn make(root: &std::path::Path, arithmetic: LinearArithmetic, chunk: u64, host: Host) -> Rt {
    let rt = runtime(root, BIG, ReferenceFaultPlan::new())
        .0
        .with_linear_arithmetic(arithmetic)
        .with_prompt_chunk(chunk);
    let rt = ok(rt.with_host_attention_layers(host.layers));
    match host.reserved {
        true => ok(rt.reserve_host_rows(ROWS)),
        false => rt,
    }
}

/// A conversation that goes on, one that is parked for another and returns at
/// its end, and one that returns at its mark. With the draft head nothing is
/// parked, so there only the first is a reuse and the others are read again.
fn turns(rt: &mut Rt, length: usize, tau: Option<f32>) -> u64 {
    ok(rt.drop_retained_sequence());
    let parks = !rt.qwen4_draft_enabled();
    let mut digest = Digest::new();
    let mut turn = |rt: &mut Rt, ids: &[u64]| {
        let outcome = generate(rt, ids, tau);
        digest.outcome(&outcome);
        if parks {
            ok(rt.poison_spare_rows());
        }
        let reply: Vec<u64> = outcome.tokens().iter().map(|t| t.value()).collect();
        (reply, outcome.reused_prompt_tokens())
    };
    let mut ids = prompt(1, length);
    let (reply, _) = turn(rt, &ids);
    // The reused prefix: the last prompt, the reply and two more tokens.
    ids.extend(reply);
    ids.extend([2, 9]);
    let (reply, reused) = turn(rt, &ids);
    assert!(reused > 0, "length {length}: nothing reused");
    turn(rt, &prompt(2, 17));
    assert_eq!(rt.parked_conversation_tokens().len(), usize::from(parks));
    ids.extend(reply);
    ids.extend([4, 1, 6]);
    let (_, reused) = turn(rt, &ids);
    assert_eq!(reused > 0, parks, "length {length}: returned");
    turn(rt, &prompt(3, 9));
    // Another reply to the same prompt, from the mark of the parked one.
    ids.extend([(ids[0] + 1) % VOCABULARY, 8]);
    turn(rt, &ids);
    digest.0
}

/// `streams` sequences decoded together, of lengths from `length` upwards.
fn together(rt: &mut Rt, streams: usize, length: usize) -> u64 {
    let mut digest = Digest::new();
    let mut state = ok(rt.new_qwen4_streams(streams as u64, ROWS));
    let mut next = Vec::new();
    for slot in 0..streams {
        let ids: Vec<TokenId> = prompt(slot as u64 + 1, length + 3 * slot)
            .into_iter()
            .map(TokenId::new)
            .collect();
        let (last, earlier) = ids.split_last().expect("a prompt");
        if !earlier.is_empty() {
            ok(rt.read_qwen4_stream_prompt(&mut state, slot, earlier));
        }
        next.push(*last);
    }
    for _ in 0..NEW_TOKENS {
        let batch: Vec<(usize, TokenId)> = next.iter().copied().enumerate().collect();
        let logits = ok(rt.run_qwen4_streams_step(&mut state, &batch));
        for (slot, logits) in logits.iter().enumerate() {
            next[slot] = ok(select_next_token(logits));
            digest.word(next[slot].value());
            for value in logits {
                digest.word(u64::from(value.to_bits()));
            }
        }
    }
    ok(rt.release_qwen4_streams(state));
    digest.0
}

struct Fixtures {
    /// Name and fixture of the runs without a draft head.
    plain: [(&'static str, Fixture); 3],
    draft: DraftFixture,
}

fn fixtures() -> Fixtures {
    let mut two_layers = tiny_config_json();
    two_layers["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "full_attention",
        "full_attention"
    ]);
    Fixtures {
        plain: [
            ("plain", fixture(&tiny_config_json())),
            ("two layers", fixture(&two_layers)),
            ("packed", packed_fixture()),
        ],
        draft: draft_fixture(8),
    }
}

/// The runs without a draft head of one fixture, in a fixed order: the lone
/// prompts, `streams` sequences decoded together, then the turns.
fn plain_runs(
    (name, f): &(&'static str, Fixture),
    (arithmetic, chunk, host): (LinearArithmetic, u64, Host),
    streams: &[usize],
    all: &mut Vec<(String, u64)>,
) {
    let mut rt = make(&f.root, arithmetic, chunk, host);
    for length in LENGTHS {
        let mut digest = Digest::new();
        digest.outcome(&generate(&mut rt, &prompt(1, length), None));
        all.push((format!("{name} prompt {length}"), digest.0));
    }
    for &streams in streams {
        for length in TURN_LENGTHS {
            let digest = together(&mut rt, streams, length);
            all.push((format!("{name} streams {streams} from {length}"), digest));
        }
    }
    let mut rt = make(&f.root, arithmetic, chunk, host)
        .with_sequence_reuse(ROWS)
        .with_conversation_parking(Some(1 << 30));
    for length in TURN_LENGTHS {
        let digest = turns(&mut rt, length, None);
        all.push((format!("{name} turns {length}"), digest));
    }
}

/// The name and digest of every run under one arithmetic and prompt chunk, in a
/// fixed order.
fn runs(fixtures: &Fixtures, arithmetic: LinearArithmetic, chunk: u64) -> Vec<(String, u64)> {
    let mut all = Vec::new();
    for f in &fixtures.plain {
        plain_runs(f, (arithmetic, chunk, ON_DEVICE), &[1, 3], &mut all);
    }
    for tau in [None, Some(0.0), Some(0.5)] {
        let mut rt = make(&fixtures.draft.root, arithmetic, chunk, ON_DEVICE)
            .with_sequence_reuse(ROWS)
            .with_conversation_parking(Some(1 << 30));
        if tau.is_some() {
            ok(rt.enable_qwen4_draft());
        }
        for length in TURN_LENGTHS {
            let digest = turns(&mut rt, length, tau);
            all.push((format!("draft {tau:?} turns {length}"), digest));
        }
    }
    all
}

/// Every arithmetic and chunk size must give the one pinned digest of a run.
#[test]
fn tokens_and_logits_are_those_of_the_f32_state() {
    let fixtures = fixtures();
    let mut differing = Vec::new();
    for arithmetic in ARITHMETIC {
        for chunk in CHUNKS {
            let got = runs(&fixtures, arithmetic, chunk);
            let digests: Vec<String> = got.iter().map(|(_, d)| format!("{d:#018x}")).collect();
            assert_eq!(
                got.len(),
                EXPECTED.len(),
                "digests: [{}]",
                digests.join(", ")
            );
            differing.extend(
                got.iter()
                    .zip(EXPECTED)
                    .filter(|((_, got), want)| got != *want)
                    .map(|((name, _), _)| format!("{name}, {arithmetic:?} chunk {chunk}")),
            );
        }
    }
    assert!(differing.is_empty(), "cases that differ: {differing:#?}");
}

/// Entries of `EXPECTED` each plain fixture has: the lone prompts, one and three
/// streams, then the turns.
const PER_FIXTURE: usize = LENGTHS.len() + 3 * TURN_LENGTHS.len();

/// The pinned digests of fixture `at` without the runs of several streams, which
/// take no rows in host memory.
fn expected_alone(at: usize) -> Vec<u64> {
    let start = at * PER_FIXTURE;
    let one_stream = LENGTHS.len() + TURN_LENGTHS.len();
    let turns = start + PER_FIXTURE - TURN_LENGTHS.len();
    [
        &EXPECTED[start..start + one_stream],
        &EXPECTED[turns..start + PER_FIXTURE],
    ]
    .concat()
}

/// Keys and values in pinned host memory, of one attention layer and of all of
/// them, leave every digest of a run without several streams or the draft head.
#[test]
fn rows_in_host_memory_give_the_digests_of_rows_on_the_device() {
    let fixtures = fixtures();
    let mut differing = Vec::new();
    for (at, f) in fixtures.plain.iter().enumerate() {
        let rt = make(&f.1.root, LinearArithmetic::Precise, 1, ON_DEVICE);
        let all = qwen4_attention_layer_count(rt.plan());
        assert!(all >= 1, "{}: no attention layer", f.0);
        let mut counts = vec![1, all];
        counts.dedup();
        let hosts = counts
            .iter()
            .flat_map(|&layers| [false, true].map(|reserved| Host { layers, reserved }));
        for host in hosts {
            for arithmetic in ARITHMETIC {
                for chunk in CHUNKS {
                    let mut got = Vec::new();
                    plain_runs(f, (arithmetic, chunk, host), &[1], &mut got);
                    let want = expected_alone(at);
                    assert_eq!(got.len(), want.len());
                    differing.extend(
                        got.iter()
                            .zip(&want)
                            .filter(|((_, got), want)| got != *want)
                            .map(|((name, _), _)| {
                                let Host { layers, reserved } = host;
                                format!(
                                    "{name}, {layers} in host (reserved {reserved}), \
                                     {arithmetic:?} chunk {chunk}"
                                )
                            }),
                    );
                }
            }
        }
    }
    assert!(differing.is_empty(), "cases that differ: {differing:#?}");
}

#[rustfmt::skip]
const EXPECTED: &[u64] = &[
    0xd808b32033668bdf, 0xbce8afe51895f202, 0x84971277b31453f9, 0x02780c96ed7b31a4,
    0x07fcfd945196a7e3, 0x6773699028f287dd, 0x8525ffd3f8044598, 0x86995413cc9b871e,
    0x55488d362dd8b259, 0x1163ba2042e31d81, 0x9b6169c09d9bc34d, 0x934efa58ed6c60db,
    0x907931dc800d1dee, 0xd32a061eb19ebe3a, 0x0deda7936f8de163, 0x1d833c8a7bdc0ea4,
    0x170b357465a57a0c, 0x8a25fb871e7f8594, 0x4b38d9cd83de34bd, 0x367cc273d9adf87f,
    0x4ae6c5c487c572ca, 0x624a507ef3858e2f, 0x3ef596c5829859d3, 0x664ad1b26c793f2e,
    0x405768dbbcf5f57f, 0x24ca0779319a1cb2, 0x47738beaba88f562, 0x60548bd3de79eef8,
    0x0d060519fd2ab38a, 0xa476428465d40112, 0x348aec0e5195525f, 0x467ba17e3d068fa6,
    0x503cdaba878cb52b, 0xf1ba9c9d8267d850, 0x4047de0ad4781781, 0x8d94f939c8c44829,
    0xdd763c19f83d6159, 0xe7873294e3eb15cc, 0x9eac1f92deeb9cb6, 0xd35bcc8f354e6921,
    0x54d6ac4c6d68b8f0, 0x73e89768b4f6d101, 0x58492a46dc44db52, 0xef6cfcc4cc001bbb,
    0x04e153c5a8353cf4, 0xfdcecf9fa258120a, 0x2005c59f23c84f0f, 0x317983c053345885,
    0x5ad302b28dbde42f, 0xd377a63753de4540, 0x4bf06ca099ab0705, 0xe7d510500ea8bdc4,
    0x837aeef2bff4aef5, 0x64166ed0d14a5c14, 0xd5abd2f28bcf7e89, 0x6d5f5f60b6a8453e,
    0x56ca173123070d3c, 0xafaa8c0a4e90537a, 0xdf46f82b626e1701, 0x4918bb0ab1c19b91,
    0xb7658a1a5ffaee59, 0x83aa53024ac301df, 0xb73238ea4e4d0f2e, 0x27c09c46120b8953,
    0x3f3a5c9a1d61615f, 0x3b9f05c87a5d331d, 0xea92c456b72df2b1, 0x086e3824dc7d11ff,
    0xb6d120912e0f0462, 0xdc3efea891860f66, 0xc9c3651939fe5851, 0xf47df652c7979572,
    0x0cbadcbdcd73ede6, 0x2b05a67e607a2531, 0x5f3d35fdc6bdb205, 0xf7d3d7d4c62735de,
    0xed7b445fffb39fa3, 0x148b806663a2c597, 0x12d5d31dcacdf024, 0x8e7c9ef4b96807ba,
    0x4337b364952a5586, 0xaace8013db1297d2, 0x5e7c159df5e58dc8, 0xb52dabe589584812,
    0x8fc70137464826ec, 0xdbc6ff7c5a114637, 0x39c34aad21216f7b, 0x03bc6fe330b78d2f,
    0xde7fef45d0970c05, 0xb099b609add55a5b, 0x405768dbbcf5f57f, 0x24ca0779319a1cb2,
    0x47738beaba88f562, 0x60548bd3de79eef8, 0x0d060519fd2ab38a, 0xa476428465d40112,
    0xae32ba4e3ead0a47, 0xce86a32e7fde1e92, 0xe2bf425d7b2f050e, 0xed3c516b11c27878,
    0x3bd1a35ddd67c1e6, 0x850359576fb645ce, 0xae32ba4e3ead0a47, 0xce86a32e7fde1e92,
    0xe2bf425d7b2f050e, 0xed3c516b11c27878, 0x3bd1a35ddd67c1e6, 0x850359576fb645ce,
];
