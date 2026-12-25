//! What fast decode (split attention sums, fused recurrence) costs a reply past 2048 keys, which `qwen4_fast_quality.rs`
//! does not reach. Ignored: needs ROCm, a Qwen4 pack and the texts of `ATLAS_QWEN4_EVAL_CORPUS`; run
//! in release with `--nocapture`.

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{LinearArithmetic, Summation, TokenId, TokenPosition};
use atlas_runtime::Runtime;
use atlas_testkit::ok;

use super::qwen4_fast_calls::FastCalls;
use super::qwen4_quality::{env_path, kl, load_corpus, log_softmax, q4_root};
use super::qwen4_streams_real::{DEVICE, runtime};

/// How a scored reply is computed.
#[derive(Clone, Copy, Debug)]
enum Arm {
    Precise,
    /// The prompt fast, every later token precise.
    FastPrompt,
    Fast,
}

const SCORED: usize = 448;
/// A prompt past the 2048-key limit with some tokens after the join of two texts.
const LONG_PROMPT: usize = 2112;

fn reply(rt: &mut Runtime<RocmDeviceMemory>, tokens: &[TokenId], arm: Arm) -> Vec<Vec<f32>> {
    let calls = FastCalls::so_far(rt);
    let mut state = ok(rt.new_qwen4_state(tokens.len() as u64));
    rt.set_linear_arithmetic(match arm {
        Arm::Precise => LinearArithmetic::Precise,
        Arm::FastPrompt | Arm::Fast => LinearArithmetic::Fast,
    });
    for rows in tokens[..LONG_PROMPT].chunks(512) {
        let at = TokenPosition::new(state.position());
        ok(rt.run_qwen4_prompt_chunk(rows, at, &mut state));
    }
    if matches!(arm, Arm::FastPrompt) {
        rt.set_linear_arithmetic(LinearArithmetic::Precise);
    }
    let logits = tokens[LONG_PROMPT..]
        .iter()
        .map(|token| {
            let at = TokenPosition::new(state.position());
            ok(rt.run_qwen4_token(*token, at, &mut state))
        })
        .collect();
    ok(rt.release_qwen4_state(state));
    match arm {
        Arm::Precise => calls.since(rt).assert_none_ran(),
        Arm::FastPrompt => calls.since(rt).assert_only_prompt_ran(),
        Arm::Fast => calls.since(rt).assert_all_ran(),
    }
    logits
}

fn mean_and_error(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, (variance / n).sqrt())
}

/// Texts of `ATLAS_QWEN4_EVAL_CORPUS` joined end to end, scored past 2048 keys. There is no BF16
/// reference that long, so the scores are the likelihood of the real next token and the distance
/// from the precise logits.
#[test]
#[ignore = "needs ROCm, the Qwen4 pack and ATLAS_QWEN4_EVAL_CORPUS; release, with --nocapture"]
fn qwen4_rocm_split_attention_quality_past_the_key_limit() {
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let corpus = load_corpus(&env_path("ATLAS_QWEN4_EVAL_CORPUS"), None);
    let flat: Vec<TokenId> = corpus
        .iter()
        .flatten()
        .map(|t| TokenId::new(u64::from(*t)))
        .collect();
    let mut rt = runtime(&q4_root(), Summation::Parallel);
    let (mut nll, mut far) = ([vec![], vec![], vec![]], [vec![], vec![]]);
    let mut paired = Vec::new();
    for start in (0..flat.len()).step_by(LONG_PROMPT + SCORED - 512) {
        let tokens: Vec<_> = (0..=LONG_PROMPT + SCORED)
            .map(|i| flat[(start + i) % flat.len()])
            .collect();
        let (read, _) = tokens.split_at(LONG_PROMPT + SCORED);
        let arms = [Arm::Precise, Arm::FastPrompt, Arm::Fast].map(|a| reply(&mut rt, read, a));
        assert!(arms[1] != arms[2], "the split sums did not run");
        let logs = arms.map(|a| a.iter().map(|l| log_softmax(l)).collect::<Vec<_>>());
        let mean = |values: Vec<f64>| values.iter().sum::<f64>() / values.len() as f64;
        for (all, log) in nll.iter_mut().zip(&logs) {
            let next = tokens[LONG_PROMPT + 1..].iter();
            all.push(mean(
                log.iter()
                    .zip(next)
                    .map(|(l, t)| -l[t.value() as usize])
                    .collect(),
            ));
        }
        for (all, log) in far.iter_mut().zip(&logs[1..]) {
            all.push(mean(
                logs[0].iter().zip(log).map(|(p, q)| kl(p, q)).collect(),
            ));
        }
        let at = nll[0].len() - 1;
        paired.push(nll[2][at] - nll[1][at]);
        println!(
            "text {at}: NLL precise {:.5} fast prompt {:.5} fast {:.5}; KL(precise||.) {:.3e} {:.3e}",
            nll[0][at], nll[1][at], nll[2][at], far[0][at], far[1][at]
        );
    }
    for (name, values) in ["precise", "fast prompt", "fast"].iter().zip(&nll) {
        let (mean, error) = mean_and_error(values);
        println!("NLL {name}: {mean:.5} +- {error:.5}, ppl {:.4}", mean.exp());
    }
    for (name, values) in ["fast prompt", "fast"].iter().zip(&far) {
        let (mean, error) = mean_and_error(values);
        println!("KL(precise||{name}): {mean:.4e} +- {error:.1e}");
    }
    let (mean, error) = mean_and_error(&paired);
    println!("paired NLL, fast minus fast prompt: {mean:+.5} +- {error:.5}");
}
