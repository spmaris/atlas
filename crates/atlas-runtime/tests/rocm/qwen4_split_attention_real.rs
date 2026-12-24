//! Fast mode's split attention sums on the real int8 pack: they run in decode steps only, and a
//! sequence's decode logits are the same bits alone, beside other streams and after a step of several
//! of its own tokens. Ignored: needs ROCm and the pack; run in release.

use atlas_backend_rocm::{ProfileMode, RocmDeviceMemory, profile_entries, set_profile_mode};
use atlas_core::{LinearArithmetic, Summation, TokenId, TokenPosition};
use atlas_runtime::Runtime;
use atlas_testkit::ok;

use super::qwen4_quality::argmax;
use super::qwen4_streams_real::{DEVICE, root, runtime};

const STEPS: usize = 12;
const CHUNK: usize = 256;

fn prompt(seed: u64, length: usize) -> Vec<TokenId> {
    (0..length as u64)
        .map(|i| TokenId::new((seed * 7919 + i * 104_729 + i * i * 31) % 100_000))
        .collect()
}

fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|v| v.to_bits()).collect()
}

/// The prompt but its last token in chunks, then `STEPS` greedy tokens one at a time. Returns the
/// tokens fed and each step's logits.
fn alone(rt: &mut Runtime<RocmDeviceMemory>, prompt: &[TokenId]) -> (Vec<TokenId>, Vec<Vec<u32>>) {
    let mut state = ok(rt.new_qwen4_state((prompt.len() + STEPS) as u64));
    let (last, earlier) = prompt.split_last().expect("a prompt");
    for rows in earlier.chunks(CHUNK) {
        let at = TokenPosition::new(state.position());
        ok(rt.run_qwen4_prompt_chunk(rows, at, &mut state));
    }
    let (mut fed, mut out) = (vec![*last], Vec::new());
    for step in 0..STEPS {
        let at = TokenPosition::new(state.position());
        let logits = ok(rt.run_qwen4_token(fed[step], at, &mut state));
        fed.push(TokenId::new(argmax(&logits) as u64));
        out.push(bits(&logits));
    }
    ok(rt.release_qwen4_state(state));
    (fed, out)
}

fn split_launches(calls: impl FnOnce()) -> u64 {
    set_profile_mode(ProfileMode::Calls);
    calls();
    let count = profile_entries()
        .iter()
        .filter(|e| e.name.contains("split_attention<"))
        .map(|e| e.calls)
        .sum();
    set_profile_mode(ProfileMode::Off);
    count
}

#[test]
#[ignore = "needs ROCm and the Qwen4 int8 pack (ATLAS_QWEN4_Q4D8_ROOT); release"]
fn qwen4_rocm_real_split_attention_runs_in_decode_steps_only() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut rt = runtime(
        &root("ATLAS_QWEN4_Q4D8_ROOT", "Qwen4-35B-A3B-OBLITERATED-q4d8"),
        Summation::Parallel,
    );
    let tokens = prompt(9, 600);
    for (arithmetic, in_decode) in [
        (LinearArithmetic::Precise, false),
        (LinearArithmetic::Fast, true),
    ] {
        rt.set_linear_arithmetic(arithmetic);
        let mut state = ok(rt.new_qwen4_state(tokens.len() as u64));
        let (last, earlier) = tokens.split_last().expect("a prompt");
        // Long pieces, a short one and a single token.
        for piece in [
            &earlier[..512],
            &earlier[512..515],
            &earlier[515..516],
            &earlier[516..],
        ] {
            let at = TokenPosition::new(state.position());
            let read = split_launches(|| ok(rt.run_qwen4_prompt_chunk(piece, at, &mut state)));
            assert_eq!(read, 0, "{arithmetic:?}, a piece of {}", piece.len());
        }
        let at = TokenPosition::new(state.position());
        let decode = split_launches(|| drop(ok(rt.run_qwen4_token(*last, at, &mut state))));
        assert_eq!(decode > 0, in_decode, "{arithmetic:?}: {decode} launches");
        ok(rt.release_qwen4_state(state));
    }
}

#[test]
#[ignore = "needs ROCm and the Qwen4 int8 pack (ATLAS_QWEN4_Q4D8_ROOT); release"]
fn qwen4_rocm_real_split_attention_is_the_same_alone_in_streams_and_in_several_token_steps() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut rt = runtime(
        &root("ATLAS_QWEN4_Q4D8_ROOT", "Qwen4-35B-A3B-OBLITERATED-q4d8"),
        Summation::Parallel,
    );
    rt.set_linear_arithmetic(LinearArithmetic::Fast);
    // Across the first split (192 keys), a change of split (512) and the 2048-key limit; one stays exact.
    let lengths = [2100, 187, 506, 40, 2042];
    let prompts: Vec<_> = (1..).zip(lengths).map(|(s, n)| prompt(s, n)).collect();
    let expected: Vec<_> = prompts.iter().map(|p| alone(&mut rt, p)).collect();

    for slots in [vec![0, 1], vec![0, 1, 2, 3], vec![4, 2, 1]] {
        let rows = slots.iter().map(|&n| lengths[n] + STEPS).max().unwrap_or(1);
        let mut streams = ok(rt.new_qwen4_streams(slots.len() as u64, rows as u64));
        for (slot, &n) in slots.iter().enumerate() {
            let (_, earlier) = prompts[n].split_last().expect("a prompt");
            for rows in earlier.chunks(CHUNK) {
                ok(rt.read_qwen4_stream_prompt(&mut streams, slot, rows));
            }
        }
        for step in 0..STEPS {
            let batch: Vec<_> = slots
                .iter()
                .enumerate()
                .map(|(slot, &n)| (slot, expected[n].0[step]))
                .collect();
            let logits = ok(rt.run_qwen4_streams_step(&mut streams, &batch));
            for (&n, logits) in slots.iter().zip(&logits) {
                assert!(
                    bits(logits) == expected[n].1[step],
                    "streams {slots:?}: prompt {} step {step}: logits differ",
                    lengths[n]
                );
            }
        }
        ok(rt.release_qwen4_streams(streams));
    }

    // Three tokens in one step, as a drafted step runs them, then one alone whose logits show the
    // caches and states are the same bits.
    for (n, length) in lengths.into_iter().enumerate() {
        let mut streams = ok(rt.new_qwen4_streams(1, (length + STEPS) as u64));
        let (_, earlier) = prompts[n].split_last().expect("a prompt");
        for rows in earlier.chunks(CHUNK) {
            ok(rt.read_qwen4_stream_prompt(&mut streams, 0, rows));
        }
        let (fed, logits) = &expected[n];
        for step in (0..STEPS).step_by(4) {
            let picks = ok(rt.run_qwen4_stream_greedy_rows(&mut streams, 0, &fed[step..step + 3]));
            assert_eq!(
                picks,
                fed[step + 1..step + 4],
                "prompt {length} step {step}"
            );
            let single = ok(rt.run_qwen4_streams_step(&mut streams, &[(0, fed[step + 3])]));
            assert!(
                bits(&single[0]) == logits[step + 3],
                "prompt {length} step {}: logits differ after three tokens in one step",
                step + 3
            );
        }
        ok(rt.release_qwen4_streams(streams));
    }
}
