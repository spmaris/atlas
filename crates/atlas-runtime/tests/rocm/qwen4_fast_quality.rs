//! What fast arithmetic costs a reply: each sequence's first `P` tokens are read
//! as one prompt chunk, precisely and then fast, and every later token runs alone
//! (exact but for fast mode's split attention sums and fused recurrence) and is scored against the
//! BF16 reference. Both in parallel summation order. Ignored by default, as
//! `qwen4_quality.rs`, whose helpers and environment it shares; run with
//! `--nocapture`.
//!
//! Also `ATLAS_QWEN4_EVAL_PROMPT` (optional): `P`, default 128.
//!
//! `Metrics` is shared with that test: its `seq` series hold the precise
//! prompt's values here and its `par` series the fast prompt's.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, Summation, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy,
};
use atlas_testkit::ok;

use super::qwen4_fast_calls::FastCalls;
use super::qwen4_profile::{cli_sizing, device};
use super::qwen4_quality::{
    Metrics, NpyRows, SEQ_LEN, Series, argmax, env_path, kl, load_corpus, log_softmax, q4_root,
    run_sequence,
};

/// Distances from the end of the prompt the paired KL difference is split by.
const BUCKETS: [(usize, usize); 4] = [(0, 7), (8, 31), (32, 127), (128, SEQ_LEN - 1)];

/// The logits of every token after a `prompt`-token chunk read in `arithmetic`.
fn run_after_chunk(
    runtime: &mut Runtime<RocmDeviceMemory>,
    tokens: &[u32],
    prompt: usize,
    arithmetic: LinearArithmetic,
) -> (Vec<Vec<f32>>, Duration) {
    runtime.set_linear_arithmetic(arithmetic);
    let calls = FastCalls::so_far(runtime);
    let ids: Vec<TokenId> = tokens
        .iter()
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let mut state = ok(runtime.new_qwen4_state(tokens.len() as u64));
    let started = Instant::now();
    ok(runtime.run_qwen4_prompt_chunk(&ids[..prompt], TokenPosition::new(0), &mut state));
    let logits = (prompt..ids.len())
        .map(|position| {
            ok(runtime.run_qwen4_token(
                ids[position],
                TokenPosition::new(position as u64),
                &mut state,
            ))
        })
        .collect();
    let wall = started.elapsed();
    ok(runtime.release_qwen4_state(state));
    match arithmetic {
        LinearArithmetic::Precise => calls.since(runtime).assert_none_ran(),
        // Fewer rows keep the exact linears and experts.
        LinearArithmetic::Fast if prompt < 17 => {}
        LinearArithmetic::Fast => calls.since(runtime).assert_all_ran(),
    }
    runtime.set_linear_arithmetic(LinearArithmetic::Precise);
    (logits, wall)
}

/// How many logits differ in their bits.
fn differing(a: &[Vec<f32>], b: &[Vec<f32>]) -> usize {
    assert_eq!(a.len(), b.len(), "positions");
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            assert_eq!(a.len(), b.len(), "vocab width");
            a.iter()
                .zip(b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count()
        })
        .sum()
}

fn mean_of(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Fast minus precise, each sample one sequence's mean: positions within a
/// sequence are correlated, so the error is over sequences.
#[derive(Default)]
struct Paired {
    kl: Series,
    nll: Series,
    buckets: [Series; BUCKETS.len()],
}

impl Paired {
    fn push(&mut self, metrics: &Metrics, kl_from: usize, nll_from: usize) {
        let difference = |fast: &Series, precise: &Series, from: usize| -> Vec<f64> {
            fast.0[from..]
                .iter()
                .zip(&precise.0[from..])
                .map(|(fast, precise)| fast - precise)
                .collect()
        };
        let kl = difference(&metrics.kl_ref_par, &metrics.kl_ref_seq, kl_from);
        let nll = difference(&metrics.nll_par, &metrics.nll_seq, nll_from);
        self.kl.push(mean_of(&kl));
        self.nll.push(mean_of(&nll));
        for ((low, high), series) in BUCKETS.iter().zip(&mut self.buckets) {
            if *low < kl.len() {
                series.push(mean_of(&kl[*low..kl.len().min(high + 1)]));
            }
        }
    }
}

fn report(metrics: &Metrics, paired: &Paired, prompt: usize, walls: [Duration; 2]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "== fast-prompt quality, P = {prompt}, {} sequences, {} positions ({} with a next token)",
        paired.kl.0.len(),
        metrics.kl_ref_seq.0.len(),
        metrics.nll_seq.0.len()
    );
    for series in [
        metrics.kl_ref_seq.kl_line("KL(ref||precise)"),
        metrics.kl_ref_par.kl_line("KL(ref||fast)"),
        metrics.kl_seq_par.kl_line("KL(precise||fast)"),
        metrics.top1_seq.line("top1(precise==ref)"),
        metrics.top1_par.line("top1(fast==ref)"),
        metrics.top1_seq_par.line("top1(precise==fast)"),
        metrics.nll_ref.line("NLL ref"),
        metrics.nll_seq.line("NLL precise"),
        metrics.nll_par.line("NLL fast"),
    ] {
        let _ = writeln!(out, "{series}");
    }
    let _ = writeln!(
        out,
        "ppl ref {:.4}, precise {:.4}, fast {:.4}",
        Metrics::ppl(&metrics.nll_ref),
        Metrics::ppl(&metrics.nll_seq),
        Metrics::ppl(&metrics.nll_par)
    );
    let _ = writeln!(out, "-- paired fast - precise, +- SE over sequence means");
    let _ = writeln!(out, "{}", paired.kl.line("dKL(ref||.) all"));
    let _ = writeln!(out, "{}", paired.nll.line("dNLL all"));
    for ((low, high), series) in BUCKETS.iter().zip(&paired.buckets) {
        if !series.0.is_empty() {
            let high = (*high).min(SEQ_LEN - prompt - 1);
            let label = format!("dKL(ref||.) positions {low}-{high} after the prompt");
            let _ = writeln!(out, "{}", series.line(&label));
        }
    }
    let _ = writeln!(
        out,
        "wall: precise {:.1} s, fast {:.1} s",
        walls[0].as_secs_f64(),
        walls[1].as_secs_f64()
    );
    out
}

#[test]
#[ignore = "requires ROCm, the Qwen4 q4 pack, ATLAS_QWEN4_EVAL_CORPUS and ATLAS_QWEN4_EVAL_REF, and the GPU to itself; run in release with --nocapture"]
fn qwen4_rocm_fast_prompt_quality() {
    let limit = std::env::var("ATLAS_QWEN4_EVAL_NSEQ")
        .ok()
        .map(|text| ok(text.parse::<usize>()));
    let prompt =
        std::env::var("ATLAS_QWEN4_EVAL_PROMPT").map_or(128, |text| ok(text.parse::<usize>()));
    // At least two tokens after the prompt, so each sequence has an NLL.
    assert!((1..SEQ_LEN - 1).contains(&prompt), "prompt length {prompt}");
    let corpus = load_corpus(&env_path("ATLAS_QWEN4_EVAL_CORPUS"), limit);
    let mut reference = NpyRows::open(&env_path("ATLAS_QWEN4_EVAL_REF"));
    assert!(
        reference.rows >= corpus.len() * SEQ_LEN,
        "reference has {} rows, need {}",
        reference.rows,
        corpus.len() * SEQ_LEN
    );

    let root = q4_root();
    let config_bytes = ok(std::fs::read(root.join("config.json")));
    let config: Qwen4Config = ok(serde_json::from_slice(&config_bytes));
    let checkpoint = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let plan = ok(Qwen4Adapter.build_plan(&config, &checkpoint));
    let device = device();
    let sizing = cli_sizing(&plan, &device);
    let capacity = ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(sizing.device_weights),
        ActivationStoreCapacity::new(sizing.activation),
    ));
    let capacity = ok(capacity.with_kv_caches(KvCacheStoreCapacity::new(sizing.kv)));
    let mut runtime = ok(Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(sizing.host),
        capacity,
        ok(RocmDeviceMemory::open(device)),
    ))
    .with_weight_eviction(WeightEvictionPolicy::DecayedFrequency)
    .with_embedding_source(EmbeddingSource::CheckpointRow)
    .with_stage_synchronization(StageSynchronization::Deferred {
        experts: true,
        rest: true,
    });
    ok(runtime.preload_required_weights());
    ok(runtime.preload_routed_weights());
    ok(runtime.set_summation(Summation::Parallel));

    let mut metrics = Metrics::default();
    let mut paired = Paired::default();
    let mut walls = [Duration::ZERO; 2];
    let mut changed = 0;
    for (index, tokens) in corpus.iter().enumerate() {
        let (precise, wall) =
            run_after_chunk(&mut runtime, tokens, prompt, LinearArithmetic::Precise);
        walls[0] += wall;
        if index == 0 {
            let (single, _) = run_sequence(&mut runtime, tokens, Summation::Parallel);
            assert_eq!(
                differing(&precise, &single[prompt..]),
                0,
                "a precise prompt chunk differs from token by token"
            );
            println!(
                "check: precise chunk of {prompt} equals token by token over {} positions",
                precise.len()
            );
        }
        let (fast, wall) = run_after_chunk(&mut runtime, tokens, prompt, LinearArithmetic::Fast);
        walls[1] += wall;
        let differs = differing(&precise, &fast);
        changed += differs;

        let (kl_from, nll_from) = (metrics.kl_ref_seq.0.len(), metrics.nll_seq.0.len());
        for (offset, (precise_logits, fast_logits)) in precise.iter().zip(&fast).enumerate() {
            let position = prompt + offset;
            let reference_logits = reference.row(index * SEQ_LEN + position);
            assert_eq!(reference_logits.len(), precise_logits.len(), "vocab width");
            let log_ref = log_softmax(&reference_logits);
            let log_precise = log_softmax(precise_logits);
            let log_fast = log_softmax(fast_logits);
            metrics.kl_ref_seq.push(kl(&log_ref, &log_precise));
            metrics.kl_ref_par.push(kl(&log_ref, &log_fast));
            metrics.kl_seq_par.push(kl(&log_precise, &log_fast));
            let top_ref = argmax(&reference_logits);
            let (top_precise, top_fast) = (argmax(precise_logits), argmax(fast_logits));
            metrics
                .top1_seq
                .push(f64::from(u8::from(top_precise == top_ref)));
            metrics
                .top1_par
                .push(f64::from(u8::from(top_fast == top_ref)));
            metrics
                .top1_seq_par
                .push(f64::from(u8::from(top_precise == top_fast)));
            if let Some(next) = tokens.get(position + 1) {
                let next = *next as usize;
                metrics.nll_ref.push(-log_ref[next]);
                metrics.nll_seq.push(-log_precise[next]);
                metrics.nll_par.push(-log_fast[next]);
            }
        }
        paired.push(&metrics, kl_from, nll_from);
        println!(
            "seq {index:>2}: KL(ref||precise) {:.4e} KL(ref||fast) {:.4e} KL(precise||fast) {:.4e} top1 precise {:.4} fast {:.4} precise==fast {:.4} logits differing {differs}",
            mean_of(&metrics.kl_ref_seq.0[kl_from..]),
            mean_of(&metrics.kl_ref_par.0[kl_from..]),
            mean_of(&metrics.kl_seq_par.0[kl_from..]),
            mean_of(&metrics.top1_seq.0[kl_from..]),
            mean_of(&metrics.top1_par.0[kl_from..]),
            mean_of(&metrics.top1_seq_par.0[kl_from..]),
        );
    }
    assert!(changed > 0, "the fast kernel did not run");

    let text = report(&metrics, &paired, prompt, walls);
    println!("{text}");
    if let Ok(path) = std::env::var("ATLAS_QWEN4_EVAL_OUT") {
        ok(std::fs::write(path, &text));
    }
}
