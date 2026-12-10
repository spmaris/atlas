//! Real-checkpoint comparison of the Qwen4 oracle against numpy dumps from
//! `qwen4_ref.py --raw --dump`. Ignored by default; needs
//! `ATLAS_QWEN4_ROOT` (checkpoint directory) and `ATLAS_QWEN4_DUMPS` (a
//! directory holding `raw-f32/` with `tNNN/*.npy`). Free-running F32 only.
use std::collections::BTreeMap;

use std::time::Instant;

use atlas_oracle::qwen4::{Precision, Qwen4Model, StageData};

mod qwen4_npy;
use qwen4_npy::{Npy, env_path, read_npy};

const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

#[derive(Default)]
struct Stat {
    max_abs: f32,
    max_rel: f32,
    elements: usize,
    differing: usize,
}

fn kind(name: &str) -> String {
    match name.strip_prefix('L') {
        Some(rest) if rest.as_bytes().get(2) == Some(&b'_') => rest[3..].to_owned(),
        _ => name.to_owned(),
    }
}

fn run(mode: Precision, label: &str) {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let dumps = env_path("ATLAS_QWEN4_DUMPS").join(label);
    let steps = std::fs::read_dir(&dumps).expect("dump dir").count();
    let load = Instant::now();
    let model = Qwen4Model::open(&root, mode).expect("open model");
    println!("[{label}] loaded in {:.1}s", load.elapsed().as_secs_f32());
    let mut state = model.new_state();
    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    let mut id_mismatches = Vec::new();
    let mut ours = Vec::new();
    let mut seconds = Vec::new();
    for step in 0..steps {
        let dir = dumps.join(format!("t{step:03}"));
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
        let token = meta["token"].as_u64().unwrap() as u32;
        if let Some(expected) = PROMPT.get(step) {
            assert_eq!(token, *expected, "dump prompt token");
        }
        let started = Instant::now();
        let out = model.step(&mut state, token, true).expect("step");
        seconds.push(started.elapsed().as_secs_f32());
        let mut best = 0;
        for (i, l) in out.logits.iter().enumerate() {
            if *l > out.logits[best] {
                best = i;
            }
        }
        ours.push(best as u32);
        if step + 1 >= PROMPT.len() {
            let mut top: Vec<(usize, f32)> = out.logits.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("[{label}] step {step} top3 {:?}", &top[..3]);
        }
        for (name, data) in &out.stages {
            let reference = read_npy(&dir.join(format!("{name}.npy")));
            match (data, reference) {
                (StageData::I32(a), Npy::I32(b)) => {
                    if *a != b {
                        id_mismatches.push(format!("step {step} {name}: {a:?} vs {b:?}"));
                    }
                }
                (StageData::F32(a), Npy::F32(b)) => {
                    assert_eq!(a.len(), b.len(), "{name} length");
                    let stat = stats.entry(kind(name)).or_default();
                    let before = stat.differing;
                    let mut worst = 0.0_f32;
                    for (x, y) in a.iter().zip(&b) {
                        let abs = (x - y).abs();
                        stat.max_abs = stat.max_abs.max(abs);
                        stat.max_rel = stat.max_rel.max(abs / y.abs().max(1e-3));
                        stat.elements += 1;
                        stat.differing += usize::from(x.to_bits() != y.to_bits());
                        worst = worst.max(abs);
                    }
                    if step == 0
                        && stat.differing > before
                        && std::env::var_os("ATLAS_QWEN4_VERBOSE").is_some()
                    {
                        println!(
                            "  step 0 {name}: {} of {} differ, max abs {worst:.3e}",
                            stat.differing - before,
                            a.len()
                        );
                    }
                }
                _ => panic!("{name}: dtype differs from the dump"),
            }
        }
    }
    println!("[{label}] stage kind: max abs, max rel (|d|/max(|ref|,1e-3)), differing/elements");
    for (name, s) in &stats {
        println!(
            "  {name:<16} {:>11.4e} {:>11.4e} {:>9}/{}",
            s.max_abs, s.max_rel, s.differing, s.elements
        );
    }
    let decode: Vec<f32> = seconds[PROMPT.len()..].to_vec();
    println!(
        "[{label}] seconds/token: all {:.2}, decode steps {:.2}",
        seconds.iter().sum::<f32>() / seconds.len() as f32,
        decode.iter().sum::<f32>() / decode.len().max(1) as f32
    );
    let generated = &ours[PROMPT.len() - 1..];
    println!("[{label}] greedy ids (ours, per step from the last prompt token): {generated:?}");
    let theirs: Vec<u32> = (PROMPT.len()..steps)
        .map(|s| {
            let m: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(dumps.join(format!("t{s:03}/meta.json"))).unwrap(),
            )
            .unwrap();
            m["token"].as_u64().unwrap() as u32
        })
        .collect();
    println!("[{label}] numpy greedy ids: {theirs:?}");
    println!(
        "[{label}] router id lists differing from the dump: {}",
        id_mismatches.len()
    );
    assert!(
        id_mismatches.is_empty(),
        "router ids differ: {id_mismatches:?}"
    );
    // The dump fed its own greedy choices back, so its token at step
    // PROMPT.len() + i is the greedy id of step i. The first six must
    // match (an exact logit tie occurs later). BF16 is checked teacher-forced
    // per layer in `qwen4_layers.rs`: free-running bf16 diverges by design.
    let strict_ids = 6;
    for (i, expect) in theirs.iter().take(strict_ids).enumerate() {
        assert_eq!(generated[i], *expect, "greedy id {i}");
    }
}

#[test]
#[ignore = "needs the real checkpoint and numpy dumps"]
fn qwen4_f32_matches_numpy_dump() {
    run(Precision::F32, "raw-f32");
}
