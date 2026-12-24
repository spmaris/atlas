//! The real Qwen4 draft head on ROCm fed reference trunk streams: its top-1
//! agrees with a reference head's, and multi-row calls equal single rows.
//! Ignored: needs ROCm, the stock pack with its `mtp.` head
//! (`ATLAS_QWEN4_STOCK_ROOT`) and reference rows (`ATLAS_QWEN4_DRAFT_REF`: a
//! `manifest.json` of `{name: {rows, ids, A_top1}}` and `<name>.H.f32`, each
//! row's streams as little-endian F32). Run in release.

use std::path::{Path, PathBuf};
use std::sync::PoisonError;
use std::time::Instant;

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::TokenId;
use atlas_runtime::{Qwen4Hidden, Runtime, draft_top1};
use atlas_testkit::ok;

use super::qwen4_streams_real::{DEVICE, root, runtime};

type Rt = Runtime<RocmDeviceMemory>;

struct Prompt {
    name: String,
    ids: Vec<u64>,
    want: Vec<u64>,
    hidden: Vec<f32>,
}

fn prompts(directory: &Path) -> Vec<Prompt> {
    let manifest: serde_json::Value = ok(serde_json::from_slice(&ok(std::fs::read(
        directory.join("manifest.json"),
    ))));
    let numbers = |value: &serde_json::Value| -> Vec<u64> {
        value
            .as_array()
            .map(|all| all.iter().filter_map(serde_json::Value::as_u64).collect())
            .unwrap_or_default()
    };
    let mut all = Vec::new();
    for (name, entry) in manifest.as_object().into_iter().flatten() {
        let bytes = ok(std::fs::read(directory.join(format!("{name}.H.f32"))));
        let (quads, _) = bytes.as_chunks::<4>();
        all.push(Prompt {
            name: name.clone(),
            ids: numbers(&entry["ids"]),
            want: numbers(&entry["A_top1"]),
            hidden: quads.iter().map(|q| f32::from_le_bytes(*q)).collect(),
        });
    }
    all
}

/// The directory of reference rows. Without it these tests check nothing, so
/// they fail instead of returning.
fn reference() -> String {
    match std::env::var("ATLAS_QWEN4_DRAFT_REF") {
        Ok(directory) => directory,
        Err(error) => panic!("ATLAS_QWEN4_DRAFT_REF must name the reference rows: {error}"),
    }
}

/// Head logits for rows `0..rows` of `prompt` in calls of `calls` rows each
/// (cycled), only each call's last row having logits; and the mean time of a
/// call.
fn head(
    rt: &mut Rt,
    prompt: &Prompt,
    rows: usize,
    calls: &[usize],
) -> (Vec<Option<Vec<f32>>>, f64) {
    let width = prompt.hidden.len() / prompt.want.len();
    let mut state = ok(rt.new_qwen4_state(rows as u64));
    let mut logits = Vec::with_capacity(rows);
    let (mut spent, mut count) = (0.0, 0);
    let mut j = 0;
    for size in calls.iter().cycle() {
        let end = (j + size).min(rows);
        if j == end {
            break;
        }
        let mut call: Vec<(Qwen4Hidden<_>, TokenId)> = Vec::new();
        for row in j..end {
            let values = &prompt.hidden[row * width..(row + 1) * width];
            let hidden = ok(rt.upload_qwen4_hidden(values, &mut state));
            call.push((hidden, TokenId::new(prompt.ids[row + 1])));
        }
        let started = Instant::now();
        let last = ok(rt.run_qwen4_draft_rows(call, &mut state));
        spent += started.elapsed().as_secs_f64();
        count += 1;
        logits.extend(std::iter::repeat_n(None, end - j - 1));
        logits.push(Some(last));
        j = end;
    }
    ok(rt.release_qwen4_state(state));
    (logits, spent * 1e3 / f64::from(count))
}

#[test]
#[ignore = "needs ROCm, the stock pack and reference rows; release"]
fn qwen4_rocm_real_draft_head_agrees_with_the_reference() {
    let reference = reference();
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let pack: PathBuf = root("ATLAS_QWEN4_STOCK_ROOT", "Qwen4-35B-A3B-q4d8");
    let mut rt = runtime(&pack, atlas_core::Summation::Parallel);
    ok(rt.enable_qwen4_draft());
    let (mut agree, mut total) = (0, 0);
    let prompts = prompts(Path::new(&reference));
    for prompt in &prompts {
        let rows = prompt.want.len();
        let (logits, ms) = head(&mut rt, prompt, rows, &[1]);
        let hits = logits
            .iter()
            .zip(&prompt.want)
            .filter(|(l, want)| {
                l.as_deref()
                    .and_then(draft_top1)
                    .is_some_and(|(t, _)| t.value() == **want)
            })
            .count();
        println!(
            "{}: {hits}/{rows} = {:.2}% ({ms:.3} ms/row)",
            prompt.name,
            100.0 * hits as f64 / rows as f64
        );
        agree += hits;
        total += rows;
    }
    let rate = agree as f64 / total as f64;
    println!("overall: {agree}/{total} = {:.2}%", 100.0 * rate);
    let short = ok(prompts
        .iter()
        .min_by_key(|p| p.want.len())
        .ok_or("no prompts"));
    let rows = short.want.len().min(64);
    let (single, _) = head(&mut rt, short, rows, &[1]);
    for calls in [&[2][..], &[1, 2, 3]] {
        let (multi, ms) = head(&mut rt, short, rows, calls);
        let mut compared = 0;
        for (a, b) in multi.iter().zip(&single) {
            if let (Some(a), Some(b)) = (a, b) {
                let same = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same, "{} calls {calls:?}: logits differ", short.name);
                compared += 1;
            }
        }
        println!(
            "{} calls {calls:?}: {compared} rows bit-equal ({ms:.3} ms/call)",
            short.name
        );
    }
    assert!(rate > 0.97, "agreement {rate}");
}

/// Device bytes in use now.
fn used() -> u64 {
    super::qwen4_profile::device().used_memory().unwrap_or(0)
}

#[test]
#[ignore = "needs ROCm, the stock pack and reference rows; release"]
fn qwen4_rocm_real_draft_head_follows_the_trunk() {
    let reference = reference();
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let pack: PathBuf = root("ATLAS_QWEN4_STOCK_ROOT", "Qwen4-35B-A3B-q4d8");
    let mut rt = runtime(&pack, atlas_core::Summation::Parallel);
    let before = used();
    let summary = ok(rt.enable_qwen4_draft());
    println!(
        "draft weights {} MiB, device {} -> {} MiB",
        summary.h2d_bytes >> 20,
        before >> 20,
        used() >> 20
    );
    let prompts = prompts(Path::new(&reference));
    let prompt = ok(prompts.iter().find(|p| p.name == "chat1").ok_or("chat1"));
    let tokens: Vec<TokenId> = prompt.ids[..64]
        .iter()
        .map(|id| TokenId::new(*id))
        .collect();
    let mut streams = ok(rt.new_qwen4_streams(1, 512));
    let mut kept = ok(rt.read_qwen4_stream_prompt_kept(&mut streams, 0, &tokens));
    let (mut picks, hidden) =
        ok(rt.run_qwen4_stream_greedy_rows_kept(&mut streams, 0, &[tokens[63]]));
    kept.extend(hidden);
    let mut next: Vec<u64> = tokens[1..].iter().map(|t| t.value()).collect();
    next.push(picks[0].value());
    let rows: Vec<_> = kept
        .into_iter()
        .zip(next.into_iter().map(TokenId::new))
        .collect();
    let mut drafted = draft_top1(&ok(rt.run_qwen4_stream_draft_rows(&mut streams, 0, rows)));
    let (mut hits, mut steps) = (0, 0);
    for _ in 0..200 {
        let last = picks[picks.len() - 1];
        let (pick, hidden) = ok(rt.run_qwen4_stream_greedy_rows_kept(&mut streams, 0, &[last]));
        hits += usize::from(drafted.map(|(t, _)| t) == Some(pick[0]));
        steps += 1;
        let row = ok(hidden.into_iter().next().ok_or("row"));
        drafted = draft_top1(&ok(rt.run_qwen4_stream_draft_rows(
            &mut streams,
            0,
            vec![(row, pick[0])],
        )));
        picks.extend(pick);
    }
    println!(
        "draft = next trunk pick: {hits}/{steps}; device {} MiB",
        used() >> 20
    );
    ok(rt.release_qwen4_streams(streams));
    assert!(hits * 10 > steps * 6, "acceptance {hits}/{steps}");
}

#[test]
#[ignore = "needs ROCm, the stock pack and reference rows; release"]
fn qwen4_rocm_real_draft_top_equals_the_host_top1_of_the_logits() {
    let reference = reference();
    let _device = DEVICE.lock().unwrap_or_else(PoisonError::into_inner);
    let pack: PathBuf = root("ATLAS_QWEN4_STOCK_ROOT", "Qwen4-35B-A3B-q4d8");
    let mut rt = runtime(&pack, atlas_core::Summation::Parallel);
    ok(rt.enable_qwen4_draft());
    let prompts = prompts(Path::new(&reference));
    let prompt = ok(prompts.iter().min_by_key(|p| p.want.len()).ok_or("prompts"));
    let rows = prompt.want.len().min(32);
    let width = prompt.hidden.len() / prompt.want.len();
    let mut logits_state = ok(rt.new_qwen4_state(rows as u64));
    let mut top_state = ok(rt.new_qwen4_state(rows as u64));
    let mut worst = 0.0_f64;
    for row in 0..rows {
        let values = &prompt.hidden[row * width..(row + 1) * width];
        let token = TokenId::new(prompt.ids[row + 1]);
        let a = ok(rt.upload_qwen4_hidden(values, &mut logits_state));
        let b = ok(rt.upload_qwen4_hidden(values, &mut top_state));
        let logits = ok(rt.run_qwen4_draft_rows(vec![(a, token)], &mut logits_state));
        let host = ok(draft_top1(&logits).ok_or("finite logits"));
        let (device, _) =
            ok(rt.run_qwen4_draft_top(vec![(b, token)], &mut top_state, (true, false)));
        let device = ok(device.ok_or("finite top"));
        assert_eq!(device.0, host.0, "row {row}: token");
        let relative = f64::from((device.1 - host.1).abs() / host.1);
        println!(
            "row {row}: token {} device p {:e} host p {:e} relative difference {relative:e}",
            host.0.value(),
            device.1,
            host.1
        );
        assert!(relative < 5e-3, "row {row}: probability {relative}");
        // The device sums the F32 terms in F64, so it must sit far closer to
        // that sum than to the host's sequential F32 one.
        let top = logits[usize::try_from(host.0.value()).unwrap_or(usize::MAX)];
        let sum: f64 = logits
            .iter()
            .map(|value| f64::from((value - top).exp()))
            .sum();
        let exact = ((f64::from(device.1) - 1.0 / sum) * sum).abs();
        assert!(exact < 1e-6, "row {row}: probability against F64 {exact}");
        worst = worst.max(relative);
    }
    println!(
        "{}: {rows} rows, worst relative difference {worst:e}",
        prompt.name
    );
    ok(rt.release_qwen4_state(logits_state));
    ok(rt.release_qwen4_state(top_state));
}
