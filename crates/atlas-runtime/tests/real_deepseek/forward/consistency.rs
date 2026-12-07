use super::stepped::SteppedEvidence;
use super::*;

pub(super) fn selected_layers(count: usize) -> Vec<usize> {
    if count == 0 {
        return Vec::new();
    }
    let mut layers = vec![0, count / 2, count - 1];
    layers.dedup();
    layers
}

pub(super) struct ExpectedBytes {
    pub(super) experts: BTreeMap<(u32, u32), u64>,
    pub(super) non_routed: u64,
}

pub(super) fn expected_bytes(
    plan: &ModelPlan,
    requirement: &CapacityRequirement,
) -> Result<ExpectedBytes, HarnessError> {
    let mut experts = BTreeMap::new();
    for group in plan.weight_groups() {
        if let WeightGroupKind::Expert { layer, expert } = group.kind() {
            let bytes = match group_stored_bytes(plan, group.id()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            experts.insert((*layer, *expert), bytes);
        }
    }
    Ok(ExpectedBytes {
        experts,
        non_routed: requirement.non_routed_weight_bytes,
    })
}

pub(super) fn routed_bytes(
    experts: &BTreeMap<(u32, u32), u64>,
    routed: &BTreeMap<u32, Vec<u32>>,
) -> Option<u64> {
    let mut total = 0_u64;
    for (layer, ids) in routed {
        for expert in ids {
            total = total.checked_add(*experts.get(&(*layer, *expert))?)?;
        }
    }
    Some(total)
}

/// Accounting of one run over a fresh runtime at position 0 (nothing resident):
/// every selected expert is a storage hit (`TokenExecution::selected` counts routed
/// experts only, one hit per `WeightSource`), and the checkpoint and H2D byte totals
/// (`host_residency.rs` / `device_residency.rs` sum each staged tensor's stored length)
/// are the routed experts' bytes plus every non-routed group the operations require,
/// each staged once.
pub(super) fn assert_cold_accounting(
    label: &str,
    expected: &ExpectedBytes,
    evidence: &ForwardEvidence,
    expected_device: Option<&DeviceId>,
) {
    let summary = &evidence.summary;
    assert_eq!(
        summary.vram_hits + summary.ram_hits + summary.storage_hits,
        summary.selected_expert_count,
        "{label}: tier hits account for every selected expert"
    );
    assert_eq!(summary.storage_hits, summary.selected_expert_count);
    assert_eq!((summary.ram_hits, summary.vram_hits), (0, 0));
    let observed_selections: u64 = evidence
        .routed_experts
        .values()
        .map(|ids| ids.len() as u64)
        .sum();
    assert_eq!(
        summary.selected_expert_count, observed_selections,
        "{label}: selection count against the observed routing"
    );
    let routed = match routed_bytes(&expected.experts, &evidence.routed_experts) {
        Some(value) => value,
        None => panic!("{label}: a routed expert is absent from the plan"),
    };
    let total = routed + expected.non_routed;
    assert_eq!(summary.checkpoint_bytes, summary.checkpoint_bytes_attempted);
    assert_eq!(summary.checkpoint_bytes, total, "{label}: checkpoint bytes");
    assert_eq!(summary.h2d_bytes, summary.h2d_bytes_attempted);
    assert_eq!(summary.h2d_bytes, total, "{label}: host-to-device bytes");
    assert_eq!(summary.h2d_bytes_uncertain, 0);
    let logits_bytes = evidence.logits.len() as u64 * F32_BYTES;
    assert_eq!(summary.logits_readback_bytes, logits_bytes);
    assert_eq!(summary.logits_readback_bytes_attempted, logits_bytes);
    assert_eq!(summary.logits_readback_bytes_uncertain, 0);
    assert!(!summary.measurement_saturated);
    // The routing step releases its per-token scratch (token_routing.rs:46); nothing is left over.
    assert_eq!(summary.cleanup, atlas_runtime::CleanupStatus::Released);
    assert!(summary.execution_nanoseconds > 0, "{label}: execution time");
    if let Some(device) = expected_device {
        println!("{label}: device_id={device:?}");
    }
    println!(
        "{label}: accounting routed_bytes={routed} non_routed_bytes={} total={total} (checkpoint_bytes == h2d_bytes == total)",
        expected.non_routed
    );
}

/// Whether the oracle stage `name` is fully determined by routing that matched the
/// oracle's. With no flip every stage is; with a first flip at `flip` the stages of
/// earlier layers are, and in layer `flip` only the stages before its routing.
pub(super) fn stage_asserted(name: &str, first_flip: Option<u32>) -> bool {
    let flip = match first_flip {
        None => return true,
        Some(value) => value,
    };
    let rest = match name.strip_prefix("layer_") {
        Some(value) => value,
        None => return name == "embed",
    };
    let (layer, stage) = match rest.split_once('_') {
        Some((layer, stage)) => match layer.parse::<u32>() {
            Ok(value) => (value, stage),
            Err(_) => return false,
        },
        None => return false,
    };
    layer < flip
        || (layer == flip
            && matches!(
                stage,
                "attn_norm" | "attn_out" | "hc_attn_post" | "ffn_norm"
            ))
}

/// The oracle's `embed` is one row; the runtime's embedding output is that row once per stream.
fn expanded_reference(name: &str, actual: usize, reference: &[f32]) -> Vec<f32> {
    if name == "embed" && !reference.is_empty() && actual.is_multiple_of(reference.len()) {
        return reference.repeat(actual / reference.len());
    }
    reference.to_vec()
}

fn required_stages(layers: &[usize]) -> Vec<String> {
    let mut names: Vec<String> = ["embed", "hc_head", "final_norm", "logits"]
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    for layer in layers {
        for stage in [
            "attn_norm",
            "attn_out",
            "hc_attn_post",
            "ffn_norm",
            "ffn_out",
            "hc_ffn_post",
        ] {
            names.push(format!("layer_{layer}_{stage}"));
        }
    }
    names
}

fn assert_stage_coverage(label: &str, stages: &BTreeMap<String, Vec<f32>>, layers: &[usize]) {
    for name in required_stages(layers) {
        assert!(
            stages.contains_key(&name),
            "{label}: the stepped run has no stage {name}"
        );
    }
}

/// A bit-exact path (`tolerance` is `None`) must route like the oracle: a flip
/// there is a failure, not a reason to skip stages.
fn assert_no_bit_exact_flip(
    label: &str,
    tolerance: Option<StageTolerance>,
    first_flip: Option<u32>,
) {
    if tolerance.is_none() {
        assert!(
            first_flip.is_none(),
            "{label}: routing flip at layer {first_flip:?} on a bit-exact path"
        );
    }
}

/// `|a - b|`, infinite when either is non-finite and the bits differ (`f64::max` drops NaN).
fn router_difference(actual: f32, reference: f32) -> f64 {
    if actual.to_bits() == reference.to_bits() {
        return 0.0;
    }
    let value = (f64::from(actual) - f64::from(reference)).abs();
    if value.is_nan() { f64::INFINITY } else { value }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StageTolerance {
    pub(super) logits: f64,
    pub(super) hidden: f64,
}

/// `tolerance` is `None` for a bit-exact backend, else the scaled bounds
/// `|d| <= bound * (1 + |ref|)` for the logits (and router values) and for the hidden-state stages.
pub(super) fn assert_stepped(
    label: &str,
    stepped: &SteppedEvidence,
    full: &ForwardEvidence,
    reference: &OracleReference,
    tolerance: Option<StageTolerance>,
) {
    let same_bits = stepped.logits.len() == full.logits.len()
        && stepped
            .logits
            .iter()
            .zip(&full.logits)
            .all(|(left, right)| left.to_bits() == right.to_bits());
    println!("{label}: stepped logits bit-identical to the single-call run={same_bits}");
    assert!(
        same_bits,
        "{label}: stepped logits differ from the single call"
    );
    match atlas_runtime::select_next_token(&stepped.logits) {
        Ok(token) => assert_eq!(token.value(), full.selected_token),
        Err(error) => panic!("selection failed: {error:?}"),
    }
    assert_eq!(
        stepped.routed_experts, full.routed_experts,
        "{label}: routing"
    );
    let (first_flip, _) = routing_differences(&stepped.routed_experts, &reference.routed_experts);
    println!("{label}: stage comparison first_routing_flip={first_flip:?} tolerance={tolerance:?}");
    assert_no_bit_exact_flip(label, tolerance, first_flip);
    assert_stage_coverage(label, &stepped.stages, &stepped.layers);
    let mut violations: Vec<String> = Vec::new();
    let mut asserted_stages = 0_usize;
    for (name, actual) in &stepped.stages {
        let tensor = match reference.tensors.get(name) {
            Some(value) => expanded_reference(name, actual.len(), value),
            None => panic!("{label}: the oracle has no stage {name}"),
        };
        assert!(!actual.is_empty(), "{label}: stage {name} is empty");
        assert_eq!(
            tensor.len(),
            actual.len(),
            "{label}: stage {name} length against the oracle"
        );
        let comparison = compare_logits(actual, &tensor);
        let asserted = stage_asserted(name, first_flip);
        println!(
            "{label}: stage {name} elements={} bit_mismatches={} max_abs={:e} max_scaled={:e} asserted={asserted}",
            comparison.values, comparison.bit_mismatches, comparison.max_abs, comparison.max_scaled
        );
        if !asserted {
            continue;
        }
        asserted_stages += 1;
        let within = match tolerance {
            None => comparison.bit_mismatches == 0,
            Some(bounds) => {
                let bound = if name == "logits" {
                    bounds.logits
                } else {
                    bounds.hidden
                };
                comparison.max_scaled <= bound
            }
        };
        if !within {
            violations.push(name.clone());
        }
    }
    assert!(
        violations.is_empty(),
        "{label}: stages outside the tolerance: {violations:?}"
    );
    if tolerance.is_none() {
        assert_eq!(
            asserted_stages,
            4 + 6 * stepped.layers.len(),
            "{label}: asserted stage count"
        );
    }
    for (layer, ranked) in &stepped.ranked {
        if !stepped
            .stages
            .contains_key(&format!("layer_{layer}_ffn_out"))
        {
            continue;
        }
        let (ids, scores, weights) = match reference.routing.get(layer) {
            Some(value) => value,
            None => panic!("{label}: the oracle has no routing for layer {layer}"),
        };
        let asserted = first_flip.is_none_or(|flip| *layer < flip);
        let rank_order: Vec<u32> = ranked.iter().map(|entry| entry.expert).collect();
        let oracle_order: Vec<u32> = ids.iter().map(|id| *id as u32).collect();
        let mut weight_difference = 0.0_f64;
        let mut score_difference = 0.0_f64;
        let mut bit_mismatches = 0_usize;
        for (entry, (id, weight)) in ranked.iter().zip(ids.iter().zip(weights)) {
            let atlas_weight = match entry.weight {
                Some(value) => value,
                None => panic!(
                    "{label}: layer {layer} expert {} has no normalized weight",
                    entry.expert
                ),
            };
            weight_difference = weight_difference.max(router_difference(atlas_weight, *weight));
            let score = match scores.get(*id) {
                Some(value) => *value,
                None => panic!("{label}: layer {layer} expert {id} has no oracle score"),
            };
            score_difference = score_difference.max(router_difference(entry.raw_score, score));
            bit_mismatches += usize::from(atlas_weight.to_bits() != weight.to_bits());
            bit_mismatches += usize::from(entry.raw_score.to_bits() != score.to_bits());
        }
        println!(
            "{label}: routing layer {layer} rank_order_equal={} weight_max_abs={weight_difference:e} score_max_abs={score_difference:e} bit_mismatches={bit_mismatches} asserted={asserted}",
            rank_order == oracle_order
        );
        if !asserted {
            continue;
        }
        assert_eq!(
            rank_order, oracle_order,
            "{label}: layer {layer} rank order"
        );
        match tolerance {
            None => assert_eq!(bit_mismatches, 0, "{label}: layer {layer} router values"),
            Some(bounds) => assert!(
                weight_difference <= bounds.logits && score_difference <= bounds.logits,
                "{label}: layer {layer} router values"
            ),
        }
    }
    // Staging the walk did itself is invisible to the summary: together they are the full run.
    let summary = &stepped.summary;
    assert_eq!(summary.storage_hits, full.summary.storage_hits);
    assert_eq!(
        summary.selected_expert_count,
        full.summary.selected_expert_count
    );
    assert_eq!(
        summary.checkpoint_bytes + stepped.direct_host_bytes,
        full.summary.checkpoint_bytes,
        "{label}: checkpoint bytes, summary plus direct staging"
    );
    assert_eq!(
        summary.h2d_bytes + stepped.direct_device_bytes,
        full.summary.h2d_bytes,
        "{label}: h2d bytes, summary plus direct staging"
    );
    println!(
        "{label}: stepped staging summary_checkpoint_bytes={} direct_host_bytes={} direct_device_bytes={} direct_groups={}",
        summary.checkpoint_bytes,
        stepped.direct_host_bytes,
        stepped.direct_device_bytes,
        stepped.direct_groups
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOUNDS: StageTolerance = StageTolerance {
        logits: 1e-3,
        hidden: 1e-2,
    };

    #[test]
    #[should_panic(expected = "routing flip at layer Some(3) on a bit-exact path")]
    fn a_routing_flip_on_a_bit_exact_path_panics() {
        assert_no_bit_exact_flip("cpu", None, Some(3));
    }

    #[test]
    fn a_routing_flip_is_tolerated_only_with_a_tolerance() {
        assert_no_bit_exact_flip("cpu", None, None);
        assert_no_bit_exact_flip("rocm", Some(BOUNDS), Some(3));
    }

    #[test]
    fn required_stages_are_four_plus_six_per_layer() {
        let names = required_stages(&[0, 5]);
        assert_eq!(names.len(), 4 + 6 * 2);
        assert!(names.contains(&"layer_5_hc_ffn_post".to_owned()));
        assert_eq!(selected_layers(0), Vec::<usize>::new());
    }

    #[test]
    #[should_panic(expected = "the stepped run has no stage layer_0_ffn_out")]
    fn a_missing_stage_panics() {
        let mut stages = BTreeMap::new();
        for name in required_stages(&[0]) {
            if name != "layer_0_ffn_out" {
                stages.insert(name, vec![1.0_f32]);
            }
        }
        assert_stage_coverage("cpu", &stages, &[0]);
    }

    #[test]
    fn router_difference_is_infinite_for_nan_and_zero_for_identical_bits() {
        assert_eq!(router_difference(f32::NAN, 1.0), f64::INFINITY);
        assert_eq!(router_difference(1.0, f32::NAN), f64::INFINITY);
        assert_eq!(router_difference(f32::NAN, f32::NAN), 0.0);
        assert_eq!(router_difference(1.0, 1.5), 0.5);
    }
}
