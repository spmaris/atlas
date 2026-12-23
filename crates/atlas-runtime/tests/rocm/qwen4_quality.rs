//! Quality of the parallel summation order on the Qwen4 4-bit pack: how far
//! its logits drift from a BF16 reference, against how far the sequential
//! order does. Ignored by default: needs ROCm, the pack, a release build and
//! the GPU to itself. Run with `--nocapture`; the printed summary is the result.
//!
//! Environment:
//! - `ATLAS_QWEN4_EVAL_CORPUS`: JSON file, key `eval` is an array of
//!   sequences of token ids (28 x 256).
//! - `ATLAS_QWEN4_EVAL_REF`: `.npy`, dtype `<u2` (BF16 bits), C order, shape
//!   `(nseq * 256, vocab)`; the row of (sequence i, position p) is `i * 256 + p`.
//!   Rows are read by seek, never the whole file.
//! - `ATLAS_QWEN4_EVAL_NSEQ` (optional): how many sequences, default all.
//! - `ATLAS_QWEN4_EVAL_OUT` (optional): file the summary is also written to.
//! - `ATLAS_QWEN4_Q4_ROOT`: the pack, as in `qwen4_q4.rs`.
//!
//! One runtime serves both orders (two do not fit in memory): each sequence is
//! run teacher-forced sequentially, then in parallel order with a fresh state.

use std::fmt::Write as _;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{Summation, TokenId, TokenPosition};
use atlas_models::{ModelAdapter, qwen4::Qwen4Adapter, qwen4::Qwen4Config};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, EmbeddingSource, HostStoreCapacity,
    KvCacheStoreCapacity, Runtime, RuntimeDeviceCapacity, StageSynchronization,
    WeightEvictionPolicy,
};
use atlas_testkit::ok;

use super::qwen4_profile::{cli_sizing, device};

pub(super) const SEQ_LEN: usize = 256;

pub(super) fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set")))
}

pub(super) fn q4_root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_Q4_ROOT") {
        Ok(path) => PathBuf::from(path),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen4-35B-A3B-OBLITERATED-q4"),
    }
}

/// Rows of a `<u2` C-order `.npy` matrix, read by seek.
pub(super) struct NpyRows {
    file: File,
    data_offset: u64,
    pub(super) rows: usize,
    width: usize,
}

impl NpyRows {
    pub(super) fn open(path: &Path) -> Self {
        let mut file = ok(File::open(path));
        let mut prefix = [0_u8; 10];
        ok(file.read_exact(&mut prefix));
        assert_eq!(&prefix[..6], b"\x93NUMPY", "not an npy file");
        let (header_len, prefix_len) = match prefix[6] {
            1 => (usize::from(u16::from_le_bytes([prefix[8], prefix[9]])), 10),
            2 | 3 => {
                let mut rest = [0_u8; 2];
                ok(file.read_exact(&mut rest));
                (
                    u32::from_le_bytes([prefix[8], prefix[9], rest[0], rest[1]]) as usize,
                    12,
                )
            }
            major => panic!("unsupported npy major version {major}"),
        };
        let mut header = vec![0_u8; header_len];
        ok(file.read_exact(&mut header));
        let header = ok(String::from_utf8(header));
        assert!(
            header.contains("'<u2'") || header.contains("\"<u2\""),
            "dtype must be <u2: {header}"
        );
        assert!(
            header.contains("False"),
            "fortran_order must be False: {header}"
        );
        let shape = header
            .split("shape")
            .nth(1)
            .and_then(|rest| rest.split('(').nth(1))
            .and_then(|rest| rest.split(')').next())
            .unwrap_or_else(|| panic!("no shape in npy header: {header}"));
        let dims: Vec<usize> = shape
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .map(|part| ok(part.trim().parse()))
            .collect();
        assert_eq!(dims.len(), 2, "shape must be 2-d: {header}");
        Self {
            file,
            data_offset: (prefix_len + header_len) as u64,
            rows: dims[0],
            width: dims[1],
        }
    }

    /// The row as f32 (BF16 bits widened).
    pub(super) fn row(&mut self, index: usize) -> Vec<f32> {
        assert!(index < self.rows, "reference row {index} of {}", self.rows);
        let start = self.data_offset + (index * self.width * 2) as u64;
        ok(self.file.seek(SeekFrom::Start(start)));
        let mut bytes = vec![0_u8; self.width * 2];
        ok(self.file.read_exact(&mut bytes));
        let (pairs, _) = bytes.as_chunks::<2>();
        pairs
            .iter()
            .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
            .collect()
    }
}

pub(super) fn load_corpus(path: &Path, limit: Option<usize>) -> Vec<Vec<u32>> {
    let value: serde_json::Value = ok(serde_json::from_slice(&ok(std::fs::read(path))));
    let eval = value["eval"].as_array().expect("corpus key `eval`");
    let count = limit.map_or(eval.len(), |n| n.min(eval.len()));
    eval[..count]
        .iter()
        .map(|sequence| {
            let tokens: Vec<u32> = sequence
                .as_array()
                .expect("sequence is an array")
                .iter()
                .map(|id| u32::try_from(id.as_u64().expect("token id")).expect("token id fits"))
                .collect();
            assert_eq!(tokens.len(), SEQ_LEN, "sequence length");
            tokens
        })
        .collect()
}

/// Natural-log softmax, stable, accumulated in f64.
pub(super) fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let max = f64::from(max);
    let sum: f64 = logits.iter().map(|x| (f64::from(*x) - max).exp()).sum();
    let log_sum = max + sum.ln();
    logits.iter().map(|x| f64::from(*x) - log_sum).collect()
}

/// KL(p || q) from two log-probability vectors.
pub(super) fn kl(log_p: &[f64], log_q: &[f64]) -> f64 {
    log_p
        .iter()
        .zip(log_q)
        .map(|(lp, lq)| {
            let p = lp.exp();
            if p == 0.0 { 0.0 } else { p * (lp - lq) }
        })
        .sum()
}

pub(super) fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

#[derive(Default)]
pub(super) struct Series(pub(super) Vec<f64>);

impl Series {
    pub(super) fn push(&mut self, value: f64) {
        self.0.push(value);
    }

    pub(super) fn mean(&self) -> f64 {
        self.0.iter().sum::<f64>() / self.0.len() as f64
    }

    fn sem(&self) -> f64 {
        let n = self.0.len() as f64;
        if n < 2.0 {
            return 0.0;
        }
        let mean = self.mean();
        let variance = self.0.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (variance / n).sqrt()
    }

    fn sorted(&self) -> Vec<f64> {
        let mut values = self.0.clone();
        values.sort_by(f64::total_cmp);
        values
    }

    fn median(&self) -> f64 {
        let values = self.sorted();
        let mid = values.len() / 2;
        if values.len() % 2 == 1 {
            values[mid]
        } else {
            (values[mid - 1] + values[mid]) / 2.0
        }
    }

    fn p99(&self) -> f64 {
        let values = self.sorted();
        let rank = ((values.len() as f64 * 0.99).ceil() as usize).saturating_sub(1);
        values[rank.min(values.len() - 1)]
    }

    pub(super) fn line(&self, label: &str) -> String {
        format!("{label}: {:.6e} +- {:.2e}", self.mean(), self.sem())
    }

    pub(super) fn kl_line(&self, label: &str) -> String {
        format!(
            "{} (median {:.6e}, p99 {:.6e})",
            self.line(label),
            self.median(),
            self.p99()
        )
    }
}

#[derive(Default)]
pub(super) struct Metrics {
    pub(super) kl_ref_seq: Series,
    pub(super) kl_ref_par: Series,
    pub(super) kl_seq_par: Series,
    pub(super) top1_seq: Series,
    pub(super) top1_par: Series,
    pub(super) top1_seq_par: Series,
    pub(super) nll_ref: Series,
    pub(super) nll_seq: Series,
    pub(super) nll_par: Series,
}

impl Metrics {
    fn len(&self) -> usize {
        self.kl_ref_seq.0.len()
    }

    pub(super) fn ppl(series: &Series) -> f64 {
        series.mean().exp()
    }
}

pub(super) fn run_sequence(
    runtime: &mut Runtime<RocmDeviceMemory>,
    tokens: &[u32],
    summation: Summation,
) -> (Vec<Vec<f32>>, Duration) {
    ok(runtime.set_summation(summation));
    let mut state = ok(runtime.new_qwen4_state(tokens.len() as u64));
    let started = Instant::now();
    let logits = tokens
        .iter()
        .enumerate()
        .map(|(position, token)| {
            ok(runtime.run_qwen4_token(
                TokenId::new(u64::from(*token)),
                TokenPosition::new(position as u64),
                &mut state,
            ))
        })
        .collect();
    let wall = started.elapsed();
    ok(runtime.release_qwen4_state(state));
    (logits, wall)
}

fn summary(metrics: &Metrics, seq_wall: Duration, par_wall: Duration) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "== parallel-sum quality, {} positions", metrics.len());
    let _ = writeln!(out, "{}", metrics.kl_ref_seq.kl_line("KL(ref||seq)"));
    let _ = writeln!(out, "{}", metrics.kl_ref_par.kl_line("KL(ref||par)"));
    let _ = writeln!(out, "{}", metrics.kl_seq_par.kl_line("KL(seq||par)"));
    let _ = writeln!(out, "{}", metrics.top1_seq.line("top1(seq==ref)"));
    let _ = writeln!(out, "{}", metrics.top1_par.line("top1(par==ref)"));
    let _ = writeln!(out, "{}", metrics.top1_seq_par.line("top1(seq==par)"));
    let _ = writeln!(out, "{}", metrics.nll_ref.line("NLL ref"));
    let _ = writeln!(out, "{}", metrics.nll_seq.line("NLL seq"));
    let _ = writeln!(out, "{}", metrics.nll_par.line("NLL par"));
    let _ = writeln!(
        out,
        "ppl ref {:.4}, seq {:.4}, par {:.4}",
        Metrics::ppl(&metrics.nll_ref),
        Metrics::ppl(&metrics.nll_seq),
        Metrics::ppl(&metrics.nll_par)
    );
    let _ = writeln!(
        out,
        "wall: sequential {:.1} s, parallel {:.1} s",
        seq_wall.as_secs_f64(),
        par_wall.as_secs_f64()
    );
    out
}

#[test]
#[ignore = "requires ROCm, the Qwen4 q4 pack, ATLAS_QWEN4_EVAL_CORPUS and ATLAS_QWEN4_EVAL_REF, and the GPU to itself; run in release with --nocapture"]
fn qwen4_rocm_parallel_sum_quality() {
    let limit = std::env::var("ATLAS_QWEN4_EVAL_NSEQ")
        .ok()
        .map(|text| ok(text.parse::<usize>()));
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

    let mut metrics = Metrics::default();
    let (mut seq_wall, mut par_wall) = (Duration::ZERO, Duration::ZERO);
    for (index, tokens) in corpus.iter().enumerate() {
        let (seq, wall) = run_sequence(&mut runtime, tokens, Summation::Sequential);
        seq_wall += wall;
        let (par, wall) = run_sequence(&mut runtime, tokens, Summation::Parallel);
        par_wall += wall;
        ok(runtime.set_summation(Summation::Sequential));

        let before = metrics.len();
        for (position, (seq_logits, par_logits)) in seq.iter().zip(&par).enumerate() {
            let reference_logits = reference.row(index * SEQ_LEN + position);
            assert_eq!(reference_logits.len(), seq_logits.len(), "vocab width");
            assert_eq!(par_logits.len(), seq_logits.len(), "vocab width");
            let log_ref = log_softmax(&reference_logits);
            let log_seq = log_softmax(seq_logits);
            let log_par = log_softmax(par_logits);
            metrics.kl_ref_seq.push(kl(&log_ref, &log_seq));
            metrics.kl_ref_par.push(kl(&log_ref, &log_par));
            metrics.kl_seq_par.push(kl(&log_seq, &log_par));
            let top_ref = argmax(&reference_logits);
            let (top_seq, top_par) = (argmax(seq_logits), argmax(par_logits));
            metrics
                .top1_seq
                .push(f64::from(u8::from(top_seq == top_ref)));
            metrics
                .top1_par
                .push(f64::from(u8::from(top_par == top_ref)));
            metrics
                .top1_seq_par
                .push(f64::from(u8::from(top_seq == top_par)));
            if let Some(next) = tokens.get(position + 1) {
                let next = *next as usize;
                metrics.nll_ref.push(-log_ref[next]);
                metrics.nll_seq.push(-log_seq[next]);
                metrics.nll_par.push(-log_par[next]);
            }
        }
        let tail = |series: &Series| Series(series.0[before..].to_vec());
        println!(
            "seq {index:>2}: KL(ref||seq) {:.4e} KL(ref||par) {:.4e} KL(seq||par) {:.4e} top1 seq {:.4} par {:.4} seq==par {:.4}",
            tail(&metrics.kl_ref_seq).mean(),
            tail(&metrics.kl_ref_par).mean(),
            tail(&metrics.kl_seq_par).mean(),
            tail(&metrics.top1_seq).mean(),
            tail(&metrics.top1_par).mean(),
            tail(&metrics.top1_seq_par).mean(),
        );
    }

    let text = summary(&metrics, seq_wall, par_wall);
    println!("{text}");
    if let Ok(path) = std::env::var("ATLAS_QWEN4_EVAL_OUT") {
        ok(std::fs::write(path, &text));
    }
}
