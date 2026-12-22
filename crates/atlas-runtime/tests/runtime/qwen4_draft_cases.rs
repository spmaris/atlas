//! Draft-head runs shared by the CPU and ROCm tests: the trunk keeps every
//! row's streams, the head reads them row by row or several rows per call.

use std::path::{Path, PathBuf};

use atlas_backend::ModelBackend;
use atlas_core::TokenId;
use atlas_oracle::qwen4::{Precision, Qwen4Model};
use atlas_runtime::{Qwen4Hidden, Runtime, draft_top1};
use atlas_testkit::ok;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_draft_qwen4_checkpoint};

pub const PROMPT: [u64; 5] = [3, 7, 1, 12, 9];
pub const CAPACITY: u64 = 32;

pub struct DraftFixture {
    _directory: tempfile::TempDir,
    pub root: PathBuf,
    pub view: PathBuf,
}

/// The tiny model with an `mtp.` head, `hidden` wide.
pub fn draft_fixture(hidden: u64) -> DraftFixture {
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = serde_json::json!(hidden);
    let directory = ok(tempfile::tempdir());
    let root = directory.path().join("model");
    let view = directory.path().join("view");
    ok(std::fs::create_dir_all(&root));
    ok(std::fs::create_dir_all(&view));
    ok(write_draft_qwen4_checkpoint(&root, &view, &json));
    DraftFixture {
        _directory: directory,
        root,
        view,
    }
}

/// One trunk run and its draft head: the trunk's picks after every row, the
/// streams every row kept, and the head's logits after every row.
#[derive(Debug, PartialEq)]
pub(super) struct HeadRun {
    pub(super) picks: Vec<u64>,
    pub(super) hidden: Vec<Vec<f32>>,
    pub(super) logits: Vec<Option<Vec<f32>>>,
}

/// Runs the prompt and `steps` greedy tokens through the trunk keeping every
/// row, then the head over the rows in calls of `calls` rows each (cycled);
/// only a call's last row has logits.
pub(super) fn head_run<B: ModelBackend>(
    rt: &mut Runtime<B>,
    steps: usize,
    calls: &[usize],
) -> HeadRun {
    if !rt.qwen4_draft_enabled() {
        ok(rt.enable_qwen4_draft());
    }
    let mut state = ok(rt.new_qwen4_state(CAPACITY));
    let prompt: Vec<TokenId> = PROMPT.iter().map(|id| TokenId::new(*id)).collect();
    let (mut picks, mut kept) = ok(rt.run_qwen4_greedy_rows_kept(&prompt, &mut state));
    for _ in 0..steps {
        let last = picks[picks.len() - 1];
        let (pick, hidden) = ok(rt.run_qwen4_greedy_rows_kept(&[last], &mut state));
        picks.extend(pick);
        kept.extend(hidden);
    }
    let ids: Vec<u64> = PROMPT
        .iter()
        .copied()
        .chain(picks.iter().map(|p| p.value()))
        .collect();
    let hidden: Vec<Vec<f32>> = kept
        .iter()
        .map(|h| ok(rt.read_qwen4_hidden(h, &mut state)))
        .collect();
    let mut rows = kept
        .into_iter()
        .enumerate()
        .map(|(j, h)| (h, TokenId::new(ids[j + 1])));
    let mut logits = Vec::new();
    for size in calls.iter().cycle() {
        let call: Vec<(Qwen4Hidden<B::Allocation>, TokenId)> = rows.by_ref().take(*size).collect();
        if call.is_empty() {
            break;
        }
        let count = call.len();
        let last = ok(rt.run_qwen4_draft_rows(call, &mut state));
        logits.extend(std::iter::repeat_n(None, count - 1));
        logits.push(Some(last));
    }
    assert_eq!(state.draft_position(), Some(hidden.len() as u64));
    ok(rt.release_qwen4_state(state));
    HeadRun {
        picks: picks.iter().map(|p| p.value()).collect(),
        hidden,
        logits,
    }
}

/// The oracle's head logits for every row of `run`: the head's decoder layer
/// is the view's last layer, run on a state of its own.
pub(super) fn oracle_head(view: &Path, run: &HeadRun) -> Vec<Vec<f32>> {
    let oracle = ok(Qwen4Model::open(view, Precision::Bf16));
    let layer = oracle.config.layers.len() - 1;
    let mut state = oracle.new_state();
    let ids: Vec<u64> = PROMPT
        .iter()
        .copied()
        .chain(run.picks.iter().copied())
        .collect();
    let mut all = Vec::new();
    for (j, hidden) in run.hidden.iter().enumerate() {
        let token = ids[j + 1] as u32;
        let x = ok(oracle.draft_input(hidden, token));
        let mut stages = Vec::new();
        let y = ok(oracle.layer_forward(&mut state, layer, token, &x, None, false, &mut stages));
        state.advance();
        all.push(oracle.collapse_logits(&y));
    }
    all
}

/// The first row whose logits differ in any bit, if any.
pub(super) fn first_mismatch(a: &[Option<Vec<f32>>], b: &[Vec<f32>]) -> Option<usize> {
    a.iter().zip(b).position(|(got, want)| {
        got.as_ref().is_some_and(|got| {
            got.len() != want.len()
                || got
                    .iter()
                    .zip(want)
                    .any(|(x, y)| x.to_bits() != y.to_bits())
        })
    })
}

/// Checks a run's head against the oracle, row by row and in mixed calls.
pub(super) fn check_head<B: ModelBackend>(
    make: &dyn Fn() -> Runtime<B>,
    view: &Path,
    steps: usize,
) -> HeadRun {
    let single = head_run(&mut make(), steps, &[1]);
    let oracle = oracle_head(view, &single);
    assert_eq!(
        first_mismatch(&single.logits, &oracle),
        None,
        "single rows vs oracle"
    );
    for calls in [&[2][..], &[3, 1, 2], &[4], &[7]] {
        let multi = head_run(&mut make(), steps, calls);
        assert_eq!(multi.picks, single.picks);
        assert_eq!(
            first_mismatch(&multi.logits, &oracle),
            None,
            "calls {calls:?}"
        );
    }
    let top = single.logits.iter().flatten().filter_map(|l| draft_top1(l));
    assert!(top.clone().all(|(_, p)| p > 0.0 && p <= 1.0));
    single
}

/// The head's device pick equals the top token of its logits, one row and
/// two rows per call, for every prompt row.
pub fn check_pick<B: ModelBackend>(make: &dyn Fn() -> Runtime<B>) {
    let prompt: Vec<TokenId> = PROMPT.iter().map(|id| TokenId::new(*id)).collect();
    let mut tops = Vec::new();
    for pick in [false, true] {
        for size in [1, 2] {
            let mut rt = make();
            ok(rt.enable_qwen4_draft());
            let mut state = ok(rt.new_qwen4_state(CAPACITY));
            let kept = ok(rt.run_qwen4_prompt_chunk_kept(&prompt, &mut state));
            let mut rows: Vec<_> = kept.into_iter().zip(prompt[1..].iter().copied()).collect();
            let mut found = Vec::new();
            while !rows.is_empty() {
                let call: Vec<_> = rows.drain(..size.min(rows.len())).collect();
                found.push(match pick {
                    true => ok(rt.run_qwen4_draft_pick(call, &mut state)),
                    false => {
                        draft_top1(&ok(rt.run_qwen4_draft_rows(call, &mut state))).map(|t| t.0)
                    }
                });
            }
            for (hidden, _) in rows {
                state.recycle_hidden(hidden);
            }
            ok(rt.release_qwen4_state(state));
            tops.push(found);
        }
    }
    assert!(tops[0].iter().all(Option::is_some));
    assert_eq!(tops[0], tops[2], "one row per call");
    assert_eq!(tops[1], tops[3], "two rows per call");
}

/// The head's pick over a subset equals the top of its full logits among the
/// subset, one row and two rows per call; the list's order and repeats do not
/// matter.
pub fn check_limited_pick<B: ModelBackend>(make: &dyn Fn() -> Runtime<B>) {
    let prompt: Vec<TokenId> = PROMPT.iter().map(|id| TokenId::new(*id)).collect();
    for subset in [vec![6], vec![14, 2, 9, 2, 5], (0..16).collect::<Vec<u64>>()] {
        let list: Vec<TokenId> = subset.iter().map(|id| TokenId::new(*id)).collect();
        for size in [1, 2] {
            let mut full = Vec::new();
            for limited in [false, true] {
                let mut rt = make();
                ok(rt.enable_qwen4_draft());
                if limited {
                    assert!(ok(rt.limit_qwen4_draft_vocabulary(&list)) > 0);
                }
                let mut state = ok(rt.new_qwen4_state(CAPACITY));
                let kept = ok(rt.run_qwen4_prompt_chunk_kept(&prompt, &mut state));
                let mut rows: Vec<_> = kept.into_iter().zip(prompt[1..].iter().copied()).collect();
                let mut found = Vec::new();
                while !rows.is_empty() {
                    let call: Vec<_> = rows.drain(..size.min(rows.len())).collect();
                    found.push(if limited {
                        ok(rt.run_qwen4_draft_pick(call, &mut state))
                    } else {
                        let mut logits = ok(rt.run_qwen4_draft_rows(call, &mut state));
                        for (id, value) in (0..).zip(logits.iter_mut()) {
                            if !subset.contains(&id) {
                                *value = f32::MIN;
                            }
                        }
                        draft_top1(&logits).map(|top| top.0)
                    });
                }
                ok(rt.release_qwen4_state(state));
                match limited {
                    false => full = found,
                    true => {
                        assert!(!found.is_empty() && found.iter().all(Option::is_some));
                        assert_eq!(found, full, "subset {subset:?}, {size} rows per call");
                    }
                }
            }
        }
    }
}
