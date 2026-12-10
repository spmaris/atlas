//! Teacher-forced per-layer comparison of the BF16 oracle against the numpy
//! bf16 dump: every layer of every step runs from numpy's own layer input, so
//! each layer shows only its own rounding noise instead of 40 layers of
//! compounded divergence. Ignored by default; needs `ATLAS_QWEN4_ROOT` and
//! `ATLAS_QWEN4_DUMPS` (holding `raw-bf16/`).
use std::collections::BTreeMap;

use atlas_oracle::qwen4::{Precision, Qwen4Model, StageData};

mod qwen4_npy;
use qwen4_npy::{Npy, env_path, read_npy};

/// Units in the last place of a bf16 number: `2^(exponent - 7)`.
fn bf16_ulp(reference: f32) -> f32 {
    let exponent = reference.abs().max(f32::MIN_POSITIVE).log2().floor();
    2.0_f32.powf(exponent - 7.0)
}

/// Two error measures, because a bf16 output that is a cancellation of
/// large terms carries the rounding noise of those terms, not of its own
/// tiny magnitude:
/// - `tensor ulps`: |d| / ulp(max |ref| of the tensor);
/// - `element ulps`: |d| / ulp(ref), only over elements with |ref| >= max/16.
#[derive(Default)]
struct Stat {
    max_tensor_ulps: f32,
    worst: (usize, usize),
    max_element_ulps: f32,
    elements: usize,
    differing: usize,
    over_one: usize,
    over_two: usize,
}

impl Stat {
    fn add(&mut self, step: usize, layer: usize, ours: &[f32], theirs: &[f32]) {
        assert_eq!(ours.len(), theirs.len(), "stage length");
        let tensor_max = theirs.iter().fold(0.0_f32, |m, y| m.max(y.abs()));
        let tensor_ulp = bf16_ulp(tensor_max);
        for (x, y) in ours.iter().zip(theirs) {
            let diff = (x - y).abs();
            let tensor_ulps = diff / tensor_ulp;
            if tensor_ulps > self.max_tensor_ulps {
                self.max_tensor_ulps = tensor_ulps;
                self.worst = (step, layer);
            }
            if y.abs() >= tensor_max / 16.0 {
                self.max_element_ulps = self.max_element_ulps.max(diff / bf16_ulp(*y));
            }
            self.elements += 1;
            self.differing += usize::from(x.to_bits() != y.to_bits());
            self.over_one += usize::from(tensor_ulps > 1.0);
            self.over_two += usize::from(tensor_ulps > 2.0);
        }
    }
}

fn f32s(npy: Npy) -> Vec<f32> {
    match npy {
        Npy::F32(v) => v,
        Npy::I32(_) => panic!("expected f32"),
    }
}

fn probs(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, l| m.max(*l));
    let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

/// Describes why two selections differ: for each exchanged pair, the logit
/// and probability gap under both sides' router logits.
fn explain(
    ours: &[i32],
    theirs: &[i32],
    our_logits: &[f32],
    their_logits: &[f32],
) -> (String, f32) {
    let mut worst_gap = 0.0_f32;
    let mut gap = |l: &[f32], a: usize, b: usize| {
        let ulps = (l[a] - l[b]).abs() / bf16_ulp(l[a].abs().max(l[b].abs()));
        worst_gap = worst_gap.max(ulps);
    };
    let (po, pt) = (probs(our_logits), probs(their_logits));
    let only = |a: &[i32], b: &[i32]| -> Vec<i32> {
        a.iter().copied().filter(|e| !b.contains(e)).collect()
    };
    let (mut numpy_only, mut oracle_only) = (only(theirs, ours), only(ours, theirs));
    let by = |l: &[f32]| {
        let l = l.to_vec();
        move |a: &i32, b: &i32| l[*b as usize].total_cmp(&l[*a as usize])
    };
    numpy_only.sort_by(by(their_logits));
    oracle_only.sort_by(by(our_logits));
    let mut parts = Vec::new();
    if numpy_only.is_empty() {
        // Same set, different order: report the first misplaced neighbours.
        for w in 0..ours.len() {
            if ours[w] != theirs[w] {
                let (a, b) = (theirs[w] as usize, ours[w] as usize);
                gap(their_logits, a, b);
                gap(our_logits, a, b);
                parts.push(format!(
                    "order: numpy has {a} before {b}; numpy logit gap {:+.4} (p gap {:+.3e}), oracle logit gap {:+.4} (p gap {:+.3e})",
                    their_logits[a] - their_logits[b],
                    pt[a] - pt[b],
                    our_logits[a] - our_logits[b],
                    po[a] - po[b]
                ));
                break;
            }
        }
    }
    for (a, b) in numpy_only.iter().zip(&oracle_only) {
        let (a, b) = (*a as usize, *b as usize);
        gap(their_logits, a, b);
        gap(our_logits, a, b);
        parts.push(format!(
            "swap: numpy kept {a}, oracle kept {b}; numpy logits {:.4} vs {:.4} (p gap {:+.3e}), oracle logits {:.4} vs {:.4} (p gap {:+.3e})",
            their_logits[a], their_logits[b], pt[a] - pt[b], our_logits[a], our_logits[b], po[a] - po[b]
        ));
    }
    (parts.join("; "), worst_gap)
}

#[test]
#[ignore = "needs the real checkpoint and numpy dumps"]
fn qwen4_bf16_layers_teacher_forced_match_numpy() {
    let root = env_path("ATLAS_QWEN4_ROOT");
    let dumps = env_path("ATLAS_QWEN4_DUMPS").join("raw-bf16");
    let steps = std::fs::read_dir(&dumps).expect("dump dir").count();
    let model = Qwen4Model::open(&root, Precision::Bf16).expect("open model");
    let layers = model.config.layers.len();
    let mut state = model.new_state();
    let mut stats: BTreeMap<&str, Stat> = BTreeMap::new();
    let (mut lists, mut mismatches, mut set_swaps, mut order_swaps) = (0, 0, 0, 0);
    let (mut worst_swap_ulps, mut forced_checked, mut worst_tie_ulps) = (0.0_f32, 0, 0.0_f32);
    for step in 0..steps {
        let dir = dumps.join(format!("t{step:03}"));
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
        let token = meta["token"].as_u64().unwrap() as u32;
        let load = |name: &str| read_npy(&dir.join(format!("{name}.npy")));
        let embedding = model.embedding(token).unwrap();
        stats
            .entry("embedding")
            .or_default()
            .add(step, 0, &embedding, &f32s(load("embedding")));
        for layer in 0..layers {
            let tag = format!("L{layer:02}_");
            let input = if layer == 0 {
                model.stream_bundle(&embedding)
            } else {
                f32s(load(&format!("L{:02}_stream_out", layer - 1)))
            };
            let mut forced_state = state.clone();
            let mut stages = Vec::new();
            model
                .layer_forward(&mut state, layer, token, &input, None, true, &mut stages)
                .unwrap();
            let get = |name: &str| -> &StageData {
                &stages
                    .iter()
                    .find(|(n, _)| *n == format!("{tag}{name}"))
                    .unwrap()
                    .1
            };
            let ours = |name: &str| match get(name) {
                StageData::F32(v) => v.clone(),
                StageData::I32(_) => panic!("f32 expected"),
            };
            for (kind, name) in [
                ("ple", "ple"),
                ("attn_in", "attn_in"),
                ("attn_out", "attn_out"),
                ("mlp_in", "mlp_in"),
                ("router_logits", "router_logits"),
            ] {
                if name == "ple" && !stages.iter().any(|(n, _)| *n == format!("{tag}ple")) {
                    continue;
                }
                stats.entry(kind).or_default().add(
                    step,
                    layer,
                    &ours(name),
                    &f32s(load(&format!("{tag}{name}"))),
                );
            }
            let StageData::I32(our_ids) = get("router_ids").clone() else {
                panic!("ids")
            };
            let Npy::I32(their_ids) = load(&format!("{tag}router_ids")) else {
                panic!("ids")
            };
            let their_logits = f32s(load(&format!("{tag}router_logits")));
            let their_weights = f32s(load(&format!("{tag}router_weights")));
            let their_moe = f32s(load(&format!("{tag}moe_out")));
            let their_stream = f32s(load(&format!("{tag}stream_out")));
            lists += 1;
            if our_ids == their_ids {
                stats.entry("router_weights").or_default().add(
                    step,
                    layer,
                    &ours("router_weights"),
                    &their_weights,
                );
                stats
                    .entry("moe_out")
                    .or_default()
                    .add(step, layer, &ours("moe_out"), &their_moe);
                stats.entry("stream_out").or_default().add(
                    step,
                    layer,
                    &ours("stream_out"),
                    &their_stream,
                );
            } else {
                mismatches += 1;
                let mut a = our_ids.clone();
                let mut b = their_ids.clone();
                a.sort_unstable();
                b.sort_unstable();
                if a == b {
                    order_swaps += 1;
                } else {
                    set_swaps += 1;
                }
                let (why, gap_ulps) =
                    explain(&our_ids, &their_ids, &ours("router_logits"), &their_logits);
                println!("router mismatch step {step} layer {layer}: {why}");
                worst_tie_ulps = worst_tie_ulps.max(gap_ulps);
                // Expert math alone: replay the layer on a cloned state with
                // numpy's routing forced.
                let forced_ids: Vec<usize> = their_ids.iter().map(|e| *e as usize).collect();
                let mut forced_stages = Vec::new();
                model
                    .layer_forward(
                        &mut forced_state,
                        layer,
                        token,
                        &input,
                        Some((&forced_ids, &their_weights)),
                        true,
                        &mut forced_stages,
                    )
                    .unwrap();
                let forced = |name: &str| match &forced_stages
                    .iter()
                    .find(|(n, _)| *n == format!("{tag}{name}"))
                    .unwrap()
                    .1
                {
                    StageData::F32(v) => v.clone(),
                    StageData::I32(_) => panic!("f32 expected"),
                };
                forced_checked += 1;
                let mut moe = Stat::default();
                moe.add(step, layer, &forced("moe_out"), &their_moe);
                worst_swap_ulps = worst_swap_ulps.max(moe.max_tensor_ulps);
                stats.entry("moe_out_forced_routing").or_default().add(
                    step,
                    layer,
                    &forced("moe_out"),
                    &their_moe,
                );
                stats.entry("stream_out_forced_routing").or_default().add(
                    step,
                    layer,
                    &forced("stream_out"),
                    &their_stream,
                );
            }
        }
        state.advance();
    }
    println!(
        "stage kind: max ulps (of bf16, at the reference value), worst (step, layer), differing/elements, >1ulp, >2ulp"
    );
    for (name, s) in &stats {
        println!(
            "  {name:<27} {:>8.2} {:>8.2}  {:?}  {}/{}  {}  {}",
            s.max_tensor_ulps,
            s.max_element_ulps,
            s.worst,
            s.differing,
            s.elements,
            s.over_one,
            s.over_two
        );
    }
    println!(
        "router lists {lists}, mismatching {mismatches} (set differs {set_swaps}, order only {order_swaps}); forced-routing replays {forced_checked}, worst forced moe_out {worst_swap_ulps:.2} ulps"
    );
    println!("worst router tie gap: {worst_tie_ulps:.2} bf16 ulps of the logit");
    // Bounds (tensor ulps), set from the observed maxima with a little room:
    // observed attn_in 1, attn_out 5, mlp_in 2.5, moe_out 5, forced moe_out
    // 6, router_weights 5, stream_out 2, forced stream_out 1.9, ple 0.03.
    let bounds = [
        ("embedding", 0.0),
        ("ple", 1.0),
        ("attn_in", 2.0),
        ("attn_out", 8.0),
        ("mlp_in", 4.0),
        ("router_logits", 1.0),
        ("router_weights", 8.0),
        ("moe_out", 8.0),
        ("moe_out_forced_routing", 8.0),
        ("stream_out", 3.0),
        ("stream_out_forced_routing", 3.0),
    ];
    for (name, bound) in bounds {
        let got = stats[name].max_tensor_ulps;
        assert!(got <= bound, "{name}: {got} tensor ulps exceeds {bound}");
    }
    // Every routing mismatch is a one-ulp tie in the router logits.
    assert!(worst_tie_ulps <= 1.0, "router gap {worst_tie_ulps} ulps");
    assert_eq!(forced_checked, mismatches);
}
