//! Batched decode scenarios shared by the CPU and ROCm tests: every sequence
//! of a batch equals the same sequence decoded alone, logits bit for bit.

use atlas_backend::ModelBackend;
use atlas_core::{AttentionSums, LinearArithmetic, RecurrenceArithmetic, TokenId, TokenPosition};
use atlas_runtime::{
    GenerationError, PROMPT_CHUNK_ROWS, Qwen4Streams, Runtime, RuntimeError, StreamToken,
};
use atlas_runtime::{StreamOutput, StreamWants, select_next_token};
use atlas_testkit::ok;

pub const ROWS: u64 = 64;
const VOCABULARY: u64 = 15;

fn prompt(seed: usize, length: usize) -> Vec<TokenId> {
    (0..length as u64)
        .map(|index| TokenId::new((seed as u64 * 11 + index * 5 + 2) % VOCABULARY))
        .collect()
}

/// The highest logit's token, the first on a tie.
fn greedy(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for (index, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = index;
        }
    }
    TokenId::new(best as u64)
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

/// One sequence alone: the prompt but its last token in prompt chunks, then
/// `steps` greedy tokens; the logits of every step.
fn alone<B: ModelBackend>(rt: &mut Runtime<B>, prompt: &[TokenId], steps: usize) -> Vec<Vec<u32>> {
    let mut state = ok(rt.new_qwen4_state(ROWS));
    let (last, earlier) = prompt.split_last().expect("a prompt");
    for rows in earlier.chunks(PROMPT_CHUNK_ROWS as usize) {
        let at = TokenPosition::new(state.position());
        ok(rt.run_qwen4_prompt_chunk(rows, at, &mut state));
    }
    let mut token = *last;
    let mut out = Vec::new();
    for _ in 0..steps {
        let at = TokenPosition::new(state.position());
        let logits = ok(rt.run_qwen4_token(token, at, &mut state));
        token = greedy(&logits);
        out.push(bits(&logits));
    }
    ok(rt.release_qwen4_state(state));
    out
}

/// Sequence `i` reads a prompt of `lengths[i]` tokens and decodes `steps[i]`
/// tokens, all in one batch whose finished sequences drop out; panics unless
/// every step's logits equal the sequence decoded alone.
pub fn check_streams<B: ModelBackend>(rt: &mut Runtime<B>, lengths: &[usize], steps: &[usize]) {
    check_streams_read(rt, lengths, steps, |rt, streams, prompts| {
        for (slot, prompt) in prompts.iter().enumerate() {
            ok(rt.read_qwen4_stream_prompt(streams, slot, prompt));
        }
    });
}

/// Like `check_streams`, but the prompts are read together: at most `piece` rows
/// of each in one chunk, until all are read.
pub fn check_joined_prompts<B: ModelBackend>(
    rt: &mut Runtime<B>,
    lengths: &[usize],
    steps: &[usize],
    piece: usize,
) {
    check_streams_read(rt, lengths, steps, |rt, streams, prompts| {
        for start in (0..ROWS as usize).step_by(piece) {
            let reads: Vec<(usize, &[TokenId])> = prompts
                .iter()
                .enumerate()
                .filter_map(|(slot, prompt)| Some((slot, prompt.chunks(piece).nth(start / piece)?)))
                .collect();
            if !reads.is_empty() {
                ok(rt.read_qwen4_streams_prompts(streams, &reads));
            }
        }
    });
}

/// Panics unless joined reads that no chunk can hold are refused and leave the
/// positions alone: slots out of order, an empty read, an unknown slot, too many rows.
pub fn check_joined_refusal<B: ModelBackend>(rt: &mut Runtime<B>) {
    let mut streams = ok(rt.new_qwen4_streams(2, ROWS));
    let (short, long) = (prompt(0, 3), prompt(1, PROMPT_CHUNK_ROWS as usize));
    let refused: [&[(usize, &[TokenId])]; 5] = [
        &[],
        &[(1, &short), (0, &short)],
        &[(0, &short), (1, &[])],
        &[(0, &short), (2, &short)],
        &[(0, &short), (1, &long)],
    ];
    for reads in refused {
        let result = rt.read_qwen4_streams_prompts(&mut streams, reads);
        assert!(result.is_err(), "{} reads were taken", reads.len());
        assert_eq!(
            (streams.position(0), streams.position(1)),
            (Some(0), Some(0))
        );
    }
    ok(rt.release_qwen4_streams(streams));
}

/// `check_streams` with the prompts but their last tokens read by `read`.
fn check_streams_read<B: ModelBackend>(
    rt: &mut Runtime<B>,
    lengths: &[usize],
    steps: &[usize],
    read: impl FnOnce(&mut Runtime<B>, &mut Qwen4Streams<B::Allocation>, &[&[TokenId]]),
) {
    let prompts: Vec<_> = lengths
        .iter()
        .enumerate()
        .map(|(i, n)| prompt(i, *n))
        .collect();
    let expected: Vec<_> = prompts
        .iter()
        .zip(steps)
        .map(|(prompt, steps)| alone(rt, prompt, *steps))
        .collect();
    let mut streams = ok(rt.new_qwen4_streams(lengths.len() as u64, ROWS));
    let (mut next, earlier): (Vec<_>, Vec<_>) = prompts
        .iter()
        .map(|prompt| prompt.split_last().expect("a prompt"))
        .map(|(last, earlier)| (*last, earlier))
        .unzip();
    read(rt, &mut streams, &earlier);
    let mut got = vec![Vec::new(); lengths.len()];
    loop {
        let batch: Vec<(usize, TokenId)> = (0..lengths.len())
            .filter(|slot| got[*slot].len() < steps[*slot])
            .map(|slot| (slot, next[slot]))
            .collect();
        if batch.is_empty() {
            break;
        }
        let logits = ok(rt.run_qwen4_streams_step(&mut streams, &batch));
        for ((slot, _), logits) in batch.iter().zip(logits) {
            next[*slot] = greedy(&logits);
            got[*slot].push(bits(&logits));
        }
    }
    for (slot, length) in lengths.iter().enumerate() {
        let read = (*length + steps[slot]).saturating_sub(1) as u64;
        assert_eq!(
            streams.position(slot),
            Some(read),
            "stream {slot}: position"
        );
    }
    ok(rt.release_qwen4_streams(streams));
    for (slot, (got, expected)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(got.len(), expected.len(), "stream {slot}: steps");
        for (step, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!(a == b, "stream {slot} step {step}: logits differ");
        }
    }
}

/// Decodes the prompts in one batch, choosing each token from the logits of `run_qwen4_streams_step`
/// or, with `device`, from `run_qwen4_streams_greedy`; the tokens of each sequence.
fn decode_tokens<B: ModelBackend>(
    rt: &mut Runtime<B>,
    lengths: &[usize],
    steps: &[usize],
    device: bool,
) -> Vec<Vec<TokenId>> {
    let mut streams = ok(rt.new_qwen4_streams(lengths.len() as u64, ROWS));
    let mut next = Vec::new();
    for (slot, length) in lengths.iter().enumerate() {
        let prompt = prompt(slot, *length);
        let (last, earlier) = prompt.split_last().expect("a prompt");
        ok(rt.read_qwen4_stream_prompt(&mut streams, slot, earlier));
        next.push(*last);
    }
    let mut got = vec![Vec::new(); lengths.len()];
    loop {
        let batch: Vec<(usize, TokenId)> = (0..lengths.len())
            .filter(|slot| got[*slot].len() < steps[*slot])
            .map(|slot| (slot, next[slot]))
            .collect();
        if batch.is_empty() {
            break;
        }
        let chosen = if device {
            ok(rt.run_qwen4_streams_greedy(&mut streams, &batch))
        } else {
            let logits = ok(rt.run_qwen4_streams_step(&mut streams, &batch));
            logits.iter().map(|logits| greedy(logits)).collect()
        };
        for ((slot, _), token) in batch.iter().zip(chosen) {
            next[*slot] = token;
            got[*slot].push(token);
        }
    }
    for (slot, length) in lengths.iter().enumerate() {
        let read = (*length + steps[slot]).saturating_sub(1) as u64;
        assert_eq!(
            streams.position(slot),
            Some(read),
            "stream {slot}: position"
        );
    }
    ok(rt.release_qwen4_streams(streams));
    got
}

/// The batched greedy step returns, for every sequence, the tokens its logits give.
pub fn check_streams_greedy<B: ModelBackend>(
    rt: &mut Runtime<B>,
    lengths: &[usize],
    steps: &[usize],
) {
    let expected = decode_tokens(rt, lengths, steps, false);
    assert_eq!(decode_tokens(rt, lengths, steps, true), expected);
}

/// Who wants what in `check_wants`, by step and slot.
type Wanting = fn(usize, usize) -> StreamWants;

/// All tokens; one row's logits among tokens; one token among logits; all three in turn.
const WANTING: [Wanting; 4] = [
    |_, _| StreamWants::Token,
    |step, slot| match slot == step % 3 {
        true => StreamWants::Logits,
        false => StreamWants::Token,
    },
    |step, slot| match slot == step % 3 {
        true => StreamWants::Token,
        false => StreamWants::Logits,
    },
    |step, slot| {
        [
            StreamWants::Token,
            StreamWants::Nothing,
            StreamWants::Logits,
        ][(step + slot) % 3]
    },
];

/// Every row of a batched step returns what it wants, and that is what the
/// sequence decoded alone gives: its logits bit for bit, or the token
/// `select_next_token` picks from them.
pub fn check_wants<B: ModelBackend>(rt: &mut Runtime<B>, lengths: &[usize], steps: usize) {
    let prompts: Vec<_> = lengths
        .iter()
        .enumerate()
        .map(|(i, n)| prompt(i, *n))
        .collect();
    let expected: Vec<Vec<Vec<f32>>> = prompts
        .iter()
        .map(|prompt| alone(rt, prompt, steps))
        .map(|steps| {
            let floats = |bits: Vec<u32>| bits.into_iter().map(f32::from_bits).collect();
            steps.into_iter().map(floats).collect()
        })
        .collect();
    for (pattern, wanting) in WANTING.into_iter().enumerate() {
        let mut streams = ok(rt.new_qwen4_streams(lengths.len() as u64, ROWS));
        let mut next = Vec::new();
        for (slot, prompt) in prompts.iter().enumerate() {
            let (last, earlier) = prompt.split_last().expect("a prompt");
            ok(rt.read_qwen4_stream_prompt(&mut streams, slot, earlier));
            next.push(*last);
        }
        let mut expected: Vec<_> = expected.iter().map(|steps| steps.iter()).collect();
        for step in 0..steps {
            let batch: Vec<StreamToken> = next
                .iter()
                .enumerate()
                .map(|(slot, token)| StreamToken {
                    slot,
                    token: *token,
                    wants: wanting(step, slot),
                })
                .collect();
            let outputs = ok(rt.run_qwen4_streams_rows(&mut streams, &batch));
            assert_eq!(outputs.len(), batch.len());
            for (row, output) in batch.iter().zip(outputs) {
                let logits = expected[row.slot].next().expect("one per step");
                let token = ok(select_next_token(logits));
                next[row.slot] = token;
                let same = match (row.wants, &output) {
                    (StreamWants::Nothing, StreamOutput::Nothing) => true,
                    (StreamWants::Token, StreamOutput::Token(Ok(got))) => *got == token,
                    (StreamWants::Logits, StreamOutput::Logits(got)) => bits(got) == bits(logits),
                    _ => false,
                };
                assert!(
                    same,
                    "pattern {pattern} step {step} stream {}: wants {:?}, got {output:?}",
                    row.slot, row.wants
                );
            }
        }
        ok(rt.release_qwen4_streams(streams));
    }
}

/// Makes the head of the checkpoint in `root` give a NaN at token 9 and an
/// infinity or NaN at token 4, whatever it reads.
pub fn poison_head(root: &std::path::Path) {
    let mut poisoned = 0;
    for entry in ok(std::fs::read_dir(root)) {
        let path = ok(entry).path();
        if path.extension().is_none_or(|kind| kind != "safetensors") {
            continue;
        }
        let mut file = ok(std::fs::read(&path));
        let start = 8 + u64::from_le_bytes(ok(file[..8].try_into())) as usize;
        let header: serde_json::Value = ok(serde_json::from_slice(&file[8..start]));
        let head = &header["lm_head.weight"];
        let Some(offset) = head["data_offsets"][0].as_u64() else {
            continue;
        };
        assert_eq!(head["dtype"], "BF16");
        let columns = head["shape"][1].as_u64().expect("two dimensions") as usize;
        for (token, value) in [(4, 0x7f80_u16), (9, 0x7fc0)] {
            let at = start + offset as usize + token * columns * 2;
            file[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }
        ok(std::fs::write(&path, file));
        poisoned += 1;
    }
    assert_eq!(poisoned, 1, "checkpoint files with the head");
}

/// With the head of `poison_head`, a row that wants a token gets the error
/// `select_next_token` gives for its logits, and the step itself succeeds.
pub fn check_non_finite_tokens<B: ModelBackend>(rt: &mut Runtime<B>) {
    let mut streams = ok(rt.new_qwen4_streams(8, ROWS));
    let step = |rt: &mut Runtime<B>, streams: &mut _, wants: [StreamWants; 8]| {
        let batch: Vec<StreamToken> = wants
            .into_iter()
            .enumerate()
            .map(|(slot, wants)| StreamToken {
                slot,
                token: TokenId::new(slot as u64),
                wants,
            })
            .collect();
        ok(rt.run_qwen4_streams_rows(streams, &batch))
    };
    let (token, logits) = (StreamWants::Token, StreamWants::Logits);
    let on_host = step(rt, &mut streams, [logits; 8]);
    for slot in 0..8 {
        ok(rt.reset_qwen4_stream(&mut streams, slot));
    }
    let mut wants = [token; 8];
    wants[2] = logits;
    let mixed = step(rt, &mut streams, wants);
    for (slot, (host, mixed)) in on_host.into_iter().zip(mixed).enumerate() {
        assert_eq!(streams.position(slot), Some(1), "stream {slot}: position");
        let StreamOutput::Logits(host) = host else {
            panic!("stream {slot}: no logits");
        };
        let expected = select_next_token(&host);
        assert!(
            matches!(
                expected,
                Err(RuntimeError::NonFiniteLogit {
                    vocabulary_index: 4,
                    ..
                })
            ),
            "{expected:?}"
        );
        match mixed {
            StreamOutput::Token(got) => {
                assert_eq!(format!("{got:?}"), format!("{expected:?}"), "stream {slot}");
            }
            StreamOutput::Logits(got) => assert_eq!(bits(&got), bits(&host), "stream {slot}"),
            StreamOutput::Nothing => panic!("stream {slot}: nothing"),
        }
    }
    ok(rt.release_qwen4_streams(streams));
}

/// Like `check_streams`, but nothing is read in chunks: every prompt token
/// goes in one per batched step, without logits until the prompt's last token;
/// the wanted logits equal the sequence decoded alone, bit for bit.
/// Returns whether a step had no row wanting logits and whether one had exactly one amid others.
pub fn check_prompt_rows<B: ModelBackend>(
    rt: &mut Runtime<B>,
    lengths: &[usize],
    steps: &[usize],
) -> (bool, bool) {
    let prompts: Vec<_> = lengths
        .iter()
        .enumerate()
        .map(|(i, n)| prompt(i, *n))
        .collect();
    let expected: Vec<_> = prompts
        .iter()
        .zip(steps)
        .map(|(prompt, steps)| alone(rt, prompt, *steps))
        .collect();
    let mut streams = ok(rt.new_qwen4_streams(lengths.len() as u64, ROWS));
    let mut fed = vec![0; lengths.len()];
    let mut next = vec![TokenId::new(0); lengths.len()];
    let mut got = vec![Vec::new(); lengths.len()];
    let (mut silent, mut lone) = (false, false);
    loop {
        let batch: Vec<StreamToken> = (0..lengths.len())
            .filter(|slot| fed[*slot] < lengths[*slot] - 1 + steps[*slot])
            .map(|slot| StreamToken {
                slot,
                token: match fed[slot] < lengths[slot] {
                    true => prompts[slot][fed[slot]],
                    false => next[slot],
                },
                wants: match fed[slot] + 1 >= lengths[slot] {
                    true => StreamWants::Logits,
                    false => StreamWants::Nothing,
                },
            })
            .collect();
        if batch.is_empty() {
            break;
        }
        let wanting = batch
            .iter()
            .filter(|row| row.wants == StreamWants::Logits)
            .count();
        silent |= wanting == 0;
        lone |= wanting == 1 && batch.len() > 1;
        let logits = ok(rt.run_qwen4_streams_rows(&mut streams, &batch));
        assert_eq!(logits.len(), batch.len());
        for (row, logits) in batch.iter().zip(logits) {
            fed[row.slot] += 1;
            match (row.wants, logits) {
                (StreamWants::Logits, StreamOutput::Logits(logits)) => {
                    next[row.slot] = greedy(&logits);
                    got[row.slot].push(bits(&logits));
                }
                (StreamWants::Nothing, StreamOutput::Nothing) => {}
                (wants, output) => panic!("stream {}: wants {wants:?}, got {output:?}", row.slot),
            }
        }
    }
    for (slot, length) in lengths.iter().enumerate() {
        let read = (*length + steps[slot]).saturating_sub(1) as u64;
        assert_eq!(
            streams.position(slot),
            Some(read),
            "stream {slot}: position"
        );
    }
    ok(rt.release_qwen4_streams(streams));
    for (slot, (got, expected)) in got.iter().zip(&expected).enumerate() {
        assert_eq!(got.len(), expected.len(), "stream {slot}: steps");
        for (step, (a, b)) in got.iter().zip(expected).enumerate() {
            assert!(a == b, "stream {slot} step {step}: logits differ");
        }
    }
    (silent, lone)
}

/// Reads `prompt` into `slot` and decodes `steps` greedy tokens there alone;
/// the logits of every step.
fn decode_slot<B: ModelBackend>(
    rt: &mut Runtime<B>,
    streams: &mut atlas_runtime::Qwen4Streams<B::Allocation>,
    slot: usize,
    prompt: &[TokenId],
    steps: usize,
) -> Vec<Vec<u32>> {
    let (last, earlier) = prompt.split_last().expect("a prompt");
    ok(rt.read_qwen4_stream_prompt(streams, slot, earlier));
    let mut token = *last;
    let mut out = Vec::new();
    for _ in 0..steps {
        let logits = ok(rt.run_qwen4_streams_step(streams, &[(slot, token)]));
        token = greedy(&logits[0]);
        out.push(bits(&logits[0]));
    }
    out
}

/// A slot that decoded one prompt, then was reset, decodes a second prompt
/// exactly as a fresh set does, while its neighbour keeps its own position.
pub fn check_stream_reset<B: ModelBackend>(rt: &mut Runtime<B>) {
    let (first, second) = (prompt(3, 21), prompt(5, 9));
    let mut fresh = ok(rt.new_qwen4_streams(2, ROWS));
    let expected = decode_slot(rt, &mut fresh, 0, &second, 7);
    ok(rt.release_qwen4_streams(fresh));
    let mut streams = ok(rt.new_qwen4_streams(2, ROWS));
    decode_slot(rt, &mut streams, 0, &first, 11);
    decode_slot(rt, &mut streams, 1, &prompt(7, 4), 2);
    ok(rt.reset_qwen4_stream(&mut streams, 0));
    assert_eq!(streams.position(0), Some(0), "reset position");
    let got = decode_slot(rt, &mut streams, 0, &second, 7);
    assert_eq!(streams.position(1), Some(5), "neighbour position");
    ok(rt.release_qwen4_streams(streams));
    assert_eq!(got.len(), expected.len());
    for (step, (a, b)) in got.iter().zip(&expected).enumerate() {
        assert!(a == b, "step {step}: logits after the reset differ");
    }
}

/// Asks for more sequences than the KV store holds: the refusal names how
/// many fit, and exactly that many can be made.
pub fn check_stream_refusal<B: ModelBackend>(rt: &mut Runtime<B>) {
    let error = match rt.new_qwen4_streams(1 << 20, ROWS) {
        Ok(_) => panic!("a million sequences fit"),
        Err(error) => error,
    };
    let RuntimeError::Generation(inner) = &error else {
        panic!("not a generation error: {error}");
    };
    let GenerationError::StreamCapacity { fit, .. } = **inner else {
        panic!("not a capacity refusal: {error}");
    };
    println!("{error}");
    assert!(fit > 0, "{error}");
    let streams = ok(rt.new_qwen4_streams(fit, ROWS));
    ok(rt.release_qwen4_streams(streams));
    assert!(
        rt.new_qwen4_streams(fit + 1, ROWS).is_err(),
        "{fit} + 1 fit"
    );
}

/// With `Fast` asked for, the backend is `Precise` again after a prompt chunk,
/// kept or not, and after one that fails inside the walk.
pub fn check_precise_after_prompt<B: ModelBackend>(rt: &mut Runtime<B>) {
    rt.set_linear_arithmetic(LinearArithmetic::Fast);
    let precise = |rt: &Runtime<B>, after: &str| {
        let backend = rt.device_memory().linear_arithmetic();
        assert_eq!(backend, LinearArithmetic::Precise, "after {after}");
        assert_eq!(rt.linear_arithmetic(), LinearArithmetic::Fast);
        // Decode steps split their attention sums.
        let sums = rt.device_memory().attention_sums();
        assert_eq!(sums, AttentionSums::Split, "after {after}");
        // The recurrence is fused in prompts and decode steps alike.
        let recurrence = rt.device_memory().recurrence_arithmetic();
        assert_eq!(recurrence, RecurrenceArithmetic::Fused, "after {after}");
    };
    precise(rt, "the request");
    let tokens = prompt(3, 21);
    let start = TokenPosition::new(0);
    let mut state = ok(rt.new_qwen4_state(ROWS));
    ok(rt.run_qwen4_prompt_chunk(&tokens, start, &mut state));
    precise(rt, "a prompt chunk");
    drop(ok(rt.run_qwen4_prompt_chunk_kept(&tokens, &mut state)));
    precise(rt, "a kept prompt chunk");
    // The state is no longer at position zero.
    assert!(
        rt.run_qwen4_prompt_chunk(&tokens, start, &mut state)
            .is_err()
    );
    precise(rt, "a failed prompt chunk");
    // More rows than the state has left.
    let long = prompt(3, ROWS as usize);
    assert!(rt.run_qwen4_prompt_chunk_kept(&long, &mut state).is_err());
    precise(rt, "a failed kept prompt chunk");
    ok(rt.release_qwen4_state(state));
}
