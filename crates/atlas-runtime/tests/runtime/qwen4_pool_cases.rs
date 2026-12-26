//! The buffer pool of a stream set and of a kept sequence, shared by the CPU
//! and ROCm tests: it holds one size per use, and nothing reads what an
//! earlier use left in a buffer.

use atlas_backend::ModelBackend;
use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationRequest, Qwen4Streams, Runtime, qwen4_streams_bytes_with};
use atlas_testkit::ok;

const CAPACITY: u64 = 64;
const STREAMS: usize = 4;
const LONGEST: usize = 50;
/// The most tokens of a tiny prompt that attend to every earlier one: the block
/// after them exceeds the budget of two. Such prompts project the indexer's key
/// alone, longer ones its whole projection, so each kind holds buffers of its own.
const WITHIN_BUDGET: usize = 11;

fn prompt(length: usize, seed: u64) -> Vec<TokenId> {
    let id = |i| TokenId::new((seed * 7 + i * 5 + 3) % 15);
    (0..length as u64).map(id).collect()
}

/// A prompt of `length` tokens for `users` streams, then a step of them all.
fn round<B: ModelBackend>(
    rt: &mut Runtime<B>,
    streams: &mut Qwen4Streams<B::Allocation>,
    length: usize,
    users: usize,
) -> Vec<Vec<u32>> {
    let mut batch = Vec::new();
    for slot in 0..users {
        let ids = prompt(length, slot as u64);
        ok(rt.reset_qwen4_stream(streams, slot));
        ok(rt.read_qwen4_stream_prompt(streams, slot, &ids));
        batch.push((slot, ids[0]));
    }
    let logits = ok(rt.run_qwen4_streams_step(streams, &batch));
    let bits = |row: &Vec<f32>| row.iter().map(|value| value.to_bits()).collect();
    logits.iter().map(bits).collect()
}

/// Pool bytes that the budget reserves for `streams` beyond one row's scratch.
fn reserved<B: ModelBackend>(rt: &Runtime<B>, streams: u64) -> u64 {
    let bytes = |streams, chunk| {
        ok(qwen4_streams_bytes_with(
            rt.plan(),
            streams,
            CAPACITY,
            chunk,
        ))
    };
    bytes(streams, rt.prompt_chunk()) - streams * bytes(1, 1)
}

/// After the largest prompt of each kind and the smallest, every other prompt
/// length and batch size: the pool stays within the budget and grows no more,
/// and with NaN in every free buffer the logits are those of a new stream set.
pub fn streams_keep_one_size_per_use<B: ModelBackend>(make: &dyn Fn() -> Runtime<B>) {
    let mut rt = make();
    let mut streams = ok(rt.new_qwen4_streams(STREAMS as u64, CAPACITY));
    round(&mut rt, &mut streams, 1, 1);
    let row = ok(rt.poison_qwen4_streams_pool(&mut streams));
    for users in 1..=STREAMS {
        for length in [LONGEST, WITHIN_BUDGET, 1] {
            round(&mut rt, &mut streams, length, users);
        }
    }
    let held = ok(rt.poison_qwen4_streams_pool(&mut streams));
    let allowed = reserved(&rt, STREAMS as u64);
    println!("stream set: one row {row} B, pool {held} B, reserved extra {allowed} B");
    assert!(held - row <= allowed, "{held} B over {row} B, {allowed} B");
    let mut fresh_rt = make();
    for length in 1..=LONGEST {
        let users = 1 + length % STREAMS;
        let kept = round(&mut rt, &mut streams, length, users);
        let mut fresh = ok(fresh_rt.new_qwen4_streams(STREAMS as u64, CAPACITY));
        let expected = round(&mut fresh_rt, &mut fresh, length, users);
        ok(fresh_rt.release_qwen4_streams(fresh));
        assert_eq!(kept, expected, "{length} tokens, {users} streams");
        let now = ok(rt.poison_qwen4_streams_pool(&mut streams));
        assert_eq!(now, held, "pool after {length} tokens, {users} streams");
    }
    ok(rt.release_qwen4_streams(streams));
}

/// The same for the sequence a chat keeps between its turns.
pub fn a_kept_sequence_keeps_one_size_per_use<B: ModelBackend>(make: &dyn Fn() -> Runtime<B>) {
    let mut rt = make().with_sequence_reuse(CAPACITY);
    let mut plain = make();
    let request = |length| {
        GenerationRequest::from_prompt(
            ExecutionTraceId::new(0),
            prompt(length, 9 + length as u64),
            3,
        )
        .with_logits_digests(true)
    };
    let digests = |rt: &mut Runtime<B>, length| {
        let outcome = ok(rt.generate(request(length)));
        let steps = outcome.steps().iter();
        steps.map(|step| step.logits_digest()).collect::<Vec<_>>()
    };
    digests(&mut rt, 1);
    let row = ok(rt.poison_retained_pool());
    assert!(row > 0, "no sequence was kept");
    for length in [LONGEST, WITHIN_BUDGET, WITHIN_BUDGET + 1, 2] {
        digests(&mut rt, length);
    }
    let held = ok(rt.poison_retained_pool());
    let allowed = reserved(&rt, 1);
    println!("kept sequence: one row {row} B, pool {held} B, reserved extra {allowed} B");
    assert!(held - row <= allowed, "{held} B over {row} B, {allowed} B");
    for length in 1..=LONGEST {
        let kept = digests(&mut rt, length);
        assert_eq!(kept, digests(&mut plain, length), "{length} tokens");
        let now = ok(rt.poison_retained_pool());
        assert_eq!(now, held, "pool after {length} tokens");
    }
}
