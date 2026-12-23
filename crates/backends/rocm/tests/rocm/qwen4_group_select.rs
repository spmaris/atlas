//! The indexer's group selection on ROCm against the CPU reference's rule.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

/// Selects `count` of `scores` and reads the list back.
fn select<B: Dev + GroupedAttentionExecutionBackend>(
    b: &mut B,
    scores: &[f32],
    count: usize,
) -> Vec<u32> {
    let source = upload(b, &f32_bytes(scores));
    let mut groups = zeros(b, count as u64 * 4);
    ok(b.execute_qwen4_indexer_select(
        view(&source, scores.len() as u64 * 4),
        count as u64,
        view_mut(&mut groups, count as u64 * 4),
    ));
    read_f32(b, &groups, count)
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// Score sets of `n` groups: distinct, many ties, all equal, signed zeros,
/// negative, infinite, and neighbours that differ only in their lowest bits.
fn patterns(n: usize) -> Vec<(&'static str, Vec<f32>)> {
    let random = lcg(n as u64, n, 1000.0);
    let pick = |values: &[f32]| -> Vec<f32> {
        lcg(n as u64 + 1, n, 1000.0)
            .iter()
            .map(|r| values[(r.to_bits() >> 16) as usize % values.len()])
            .collect()
    };
    vec![
        ("random", random.clone()),
        ("ties", pick(&[0.0, 0.25, 0.5, 1.0])),
        ("equal", vec![0.75; n]),
        ("zeros", pick(&[0.0, -0.0])),
        ("negative", random.iter().map(|v| -v.abs() - 1.0).collect()),
        (
            "infinities",
            pick(&[f32::INFINITY, f32::NEG_INFINITY, -0.0, 3.0, -3.0]),
        ),
        (
            "low bits",
            (0..n)
                .map(|i| f32::from_bits(0x3f80_0000 + (i as u32 * 7919) % 613))
                .collect(),
        ),
        ("rising", (0..n).map(|i| i as f32).collect()),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_group_selection_matches_the_reference_rule() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    let known = [0.5, 2.0, 0.5, -0.0, 0.0, 2.0];
    assert_eq!(select(&mut gpu, &known, 3), [0, 1, 5]);
    assert_eq!(select(&mut gpu, &known, 5), [0, 1, 2, 3, 5]);
    assert_eq!(select(&mut gpu, &[0.0, -0.0], 1), [0]);
    for n in [1_usize, 2, 255, 256, 257, 513, 1000, 4096, 5003, 70_001] {
        for (name, scores) in patterns(n) {
            for count in [1, 2, 512, n / 2, n.saturating_sub(1), n] {
                if count == 0 || count > n {
                    continue;
                }
                let expected = select(&mut cpu, &scores, count);
                let actual = select(&mut gpu, &scores, count);
                assert!(actual == expected, "{name}: {count} of {n} groups");
            }
        }
    }
}

/// The list of a selection over scores still being computed: no wait between.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_group_selection_follows_the_score_launch() {
    const HD: u64 = 128;
    const HEADS: u64 = 4;
    const GROUPS: u64 = 3000;
    const COUNT: u64 = 512;
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    let g = ok(Qwen4IndexerGeometry::new(
        HEADS,
        HD,
        4,
        64,
        1e-6,
        1e7,
        GROUPS,
        ActivationPrecision::F32,
        StoredDType::F32,
    ));
    let norm = f32_bytes(&lcg(1, HD as usize, 0.5));
    let pooled = f32_bytes(&lcg(2, (GROUPS * HD) as usize, 1.0));
    let queries: Vec<Vec<u8>> = (0..4)
        .map(|r| f32_bytes(&lcg(10 + r, (HEADS * HD) as usize, 3.0)))
        .collect();
    let run = |b: &mut dyn FnMut(&[u8]) -> Vec<u32>| -> Vec<Vec<u32>> {
        queries.iter().map(|q| b(q)).collect()
    };
    macro_rules! chain {
        ($b:ident) => {{
            let norm = upload(&mut $b, &norm);
            let pooled = upload(&mut $b, &pooled);
            let mut scores = zeros(&mut $b, GROUPS * 4);
            let mut groups = zeros(&mut $b, COUNT * 4);
            run(&mut |query| {
                let query = upload(&mut $b, query);
                ok($b.execute_qwen4_indexer_score(
                    view(&query, HEADS * HD * 4),
                    view(&norm, HD * 4),
                    g,
                    GROUPS * 4 - 1,
                    view(&pooled, GROUPS * HD * 4),
                    view_mut(&mut scores, GROUPS * 4),
                ));
                ok($b.execute_qwen4_indexer_select(
                    view(&scores, GROUPS * 4),
                    COUNT,
                    view_mut(&mut groups, COUNT * 4),
                ));
                read_f32(&mut $b, &groups, COUNT as usize)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect()
            })
        }};
    }
    assert_eq!(chain!(gpu), chain!(cpu));
}

/// Raises a device fault, which whichever call completes next reports: it runs
/// in a process of its own, so that no other test can receive it.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_group_selection_reports_a_nan_score() {
    const CHILD: &str = "ATLAS_ROCM_NAN_SELECTION_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = "qwen4_group_select::rocm_group_selection_reports_a_nan_score";
        let status = ok(std::process::Command::new(ok(std::env::current_exe()))
            .args(["--exact", name, "--ignored"])
            .env(CHILD, "1")
            .status());
        assert!(status.success(), "the child process failed");
        return;
    }
    let mut gpu = open_gpu();
    let source = upload(&mut gpu, &f32_bytes(&[1.0, f32::NAN, 2.0]));
    let mut groups = zeros(&mut gpu, 8);
    ok(gpu.execute_qwen4_indexer_select(view(&source, 12), 2, view_mut(&mut groups, 8)));
    let done = gpu
        .wait()
        .and_then(|()| gpu.read_allocation_bytes(&groups, 0, 8));
    let message = match done {
        Ok(bytes) => format!("no error, list {bytes:?}"),
        Err(e) => e.to_string(),
    };
    assert!(message.contains("AtlasFlowFault"), "{message}");
}
