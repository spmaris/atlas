//! Real-checkpoint oracle run past the indexer budget (ignored; reads the env vars below).
use std::io::Write;
use std::time::Instant;

use atlas_oracle::qwen4::{Precision, Qwen4Model, StageData};

mod qwen4_npy;
use qwen4_npy::env_path;

const KEEP: usize = 2040;

fn long_mode() -> Precision {
    match std::env::var("ATLAS_QWEN4_LONG_MODE").as_deref() {
        Ok("bf16") => Precision::Bf16,
        _ => Precision::F32,
    }
}

#[test]
#[ignore = "needs the real checkpoint and a long id list"]
fn qwen4_runs_past_the_indexer_budget() {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let ids: Vec<u32> =
        serde_json::from_slice(&std::fs::read(env_path("ATLAS_QWEN4_LONG_IDS")).expect("ids"))
            .expect("ids json");
    let out = env_path("ATLAS_QWEN4_LONG_OUT");
    let mode = long_mode();
    assert!(ids.len() > 2052, "needs rows past the budget");
    std::fs::create_dir_all(&out).expect("out dir");
    let model = Qwen4Model::open(&root, mode).expect("open model");
    let budget = model.indexer.group_budget();
    let ratio = model.indexer.ratio;
    let mut state = model.new_state();
    let mut logits = std::fs::File::create(out.join("logits.f32")).expect("logits file");
    let mut rows = Vec::new();
    let start = Instant::now();
    for (pos, &token) in ids.iter().enumerate() {
        let capture = pos >= KEEP;
        let step = model.step(&mut state, token, capture).expect("step");
        if !capture {
            if pos % 256 == 0 {
                println!("pos {pos} {:.0}s", start.elapsed().as_secs_f32());
            }
            continue;
        }
        for x in &step.logits {
            logits.write_all(&x.to_le_bytes()).expect("write logits");
        }
        let groups: Vec<Vec<i32>> = step
            .stages
            .iter()
            .filter(|(name, _)| name.ends_with("_index_groups"))
            .map(|(_, data)| match data {
                StageData::I32(g) => g.clone(),
                StageData::F32(_) => panic!("index groups are integers"),
            })
            .collect();
        let limited = (pos + 1) / ratio > budget;
        if limited {
            assert_eq!(groups.len(), 10, "every indexed layer selects at {pos}");
            assert!(groups.iter().all(|g| g.len() == budget));
        } else {
            assert!(groups.is_empty(), "full causal at {pos}");
        }
        assert!(step.logits.iter().all(|x| x.is_finite()));
        rows.push(groups);
        println!("pos {pos} {:.0}s", start.elapsed().as_secs_f32());
    }
    let json = serde_json::to_string(&rows).expect("groups json");
    std::fs::write(out.join("groups.json"), json).expect("write groups");
}

/// Needs `ATLAS_QWEN4_IDX_DIR` with `idx_in.npy` and `groups.npy` (PyTorch groups, -1 padded).
#[test]
#[ignore = "needs the real checkpoint and captured indexer inputs"]
fn qwen4_indexer_matches_pytorch_selection() {
    use atlas_oracle::qwen4::Summation;
    use atlas_oracle::qwen4::config::LayerKind;
    use atlas_oracle::qwen4::indexer::{IndexerState, indexer_step};
    use qwen4_npy::{Npy, read_npy};

    let mode = long_mode();
    let model = Qwen4Model::open(&env_path("ATLAS_QWEN4_ROOT"), mode).expect("open");
    let dir = env_path("ATLAS_QWEN4_IDX_DIR");
    let (Npy::F32(x), Npy::I32(want)) = (
        read_npy(&dir.join("idx_in.npy")),
        read_npy(&dir.join("groups.npy")),
    ) else {
        panic!("dtypes");
    };
    let layers: Vec<usize> = (0..model.config.layers.len())
        .filter(|l| model.config.layers[*l] == LayerKind::FullAttention)
        .collect();
    let Npy::F32(scores) = read_npy(&dir.join("scores_f32.npy")) else {
        panic!("scores dtype");
    };
    let (hidden, budget) = (model.config.hidden, model.indexer.group_budget());
    let rows = x.len() / (layers.len() * hidden);
    let kept = want.len() / (layers.len() * budget);
    let width = scores.len() / (layers.len() * kept);
    let (mut agree, mut limited, mut max_diff) = (0, 0, 0.0_f32);
    for (j, &layer) in layers.iter().enumerate() {
        let w = model.indexer_weights(layer).expect("indexer");
        let mut st = IndexerState::default();
        for pos in 0..rows {
            let xi = &x[(j * rows + pos) * hidden..][..hidden];
            let order = Summation::Sequential;
            indexer_step(
                &model.config,
                &model.indexer,
                w,
                &mut st,
                xi,
                pos,
                mode,
                order,
            );
            let Some(sel) = &st.last else { continue };
            assert!(pos >= KEEP, "limited before KEEP at {pos}");
            let r = pos - KEEP;
            let at = (j * kept + r) * budget;
            let expect: Vec<usize> = want[at..at + budget]
                .iter()
                .filter(|g| **g >= 0)
                .map(|g| *g as usize)
                .collect();
            let row = &scores[(j * kept + r) * width..][..sel.scores.len()];
            for (a, b) in row.iter().zip(&sel.scores) {
                max_diff = max_diff.max((a - b).abs());
            }
            limited += 1;
            agree += usize::from(sel.groups == expect);
        }
    }
    println!("teacher-forced selection agree {agree}/{limited}, score max|d| {max_diff:e}");
    match mode {
        Precision::F32 => assert_eq!(agree, limited),
        // bf16 ulp differences (summation order) reorder near-tied groups.
        Precision::Bf16 => assert!(agree * 100 >= limited * 99, "{agree}/{limited}"),
    }
}
