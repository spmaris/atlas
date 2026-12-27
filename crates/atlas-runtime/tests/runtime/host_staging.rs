use std::collections::BTreeSet;

use atlas_backend_cpu::ReferenceFaultPlan;
use atlas_core::{ModelPlan, OperationKind, RoutingPlan, WeightGroupId};
use atlas_runtime::{device_weight_bytes_within, host_staging_bytes};
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture::ok;

use super::qwen4_draft_cases::draft_fixture;
use super::qwen4_synthetic::{BIG, runtime};

/// The bytes of each tensor, or slice of one, that a group holds.
fn member_bytes(plan: &ModelPlan, id: WeightGroupId) -> Vec<u64> {
    let group = plan.weight_group(id).expect("group in plan");
    group
        .members()
        .map(|member| {
            let tensor = plan.tensor(member.tensor()).expect("tensor in plan");
            member.resolve(tensor).expect("member bytes").byte_len()
        })
        .collect()
}

fn group_bytes(plan: &ModelPlan, id: WeightGroupId) -> u64 {
    member_bytes(plan, id).iter().sum()
}

#[test]
fn staging_bytes_are_kept_plus_routed_plus_in_flight() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);

    let mut kept_groups = BTreeSet::new();
    let mut required = BTreeSet::new();
    let mut routed = 0;
    for operation in plan.operations() {
        required.extend(operation.required_weight_groups());
        let reads_host = match operation.routing() {
            Some(RoutingPlan::Scored(p)) => p.selection_bias(),
            Some(RoutingPlan::Hashed(_)) => true,
            _ => false,
        };
        if matches!(operation.kind(), OperationKind::Routing { .. }) && reads_host {
            kept_groups.extend(operation.required_weight_groups());
        }
        if let Some(groups) = operation.routed_weight_groups() {
            let largest = groups
                .candidates()
                .map(|id| group_bytes(&plan, id))
                .max()
                .unwrap_or(0);
            routed = routed.max(groups.max_active() as u64 * largest);
        }
    }
    let kept: u64 = kept_groups.iter().map(|id| group_bytes(&plan, *id)).sum();
    let in_flight = required
        .iter()
        .map(|id| group_bytes(&plan, *id))
        .max()
        .unwrap_or(0);
    assert!(routed > 0 && in_flight > 0);
    assert_eq!(ok(host_staging_bytes(&plan)), kept + routed + in_flight);
}

/// Fills a device store of the size `device_weight_bytes_within` allows the way
/// a run does, the weights every walk needs first and then the largest experts,
/// and asserts that the allocations stay within what was available.
fn assert_a_full_store_fits(plan: &ModelPlan, draft: bool) {
    // Pages of 4 KiB: small tensors lose most of theirs, large ones little.
    fn page(byte_len: u64) -> u64 {
        byte_len.div_ceil(4096) * 4096
    }
    let taken = |id| -> u64 { member_bytes(plan, id).into_iter().map(page).sum() };
    let operations = match draft {
        true => plan.walk_operations(),
        false => plan.operations(),
    };
    let (mut needed, mut experts) = (BTreeSet::new(), BTreeSet::new());
    for operation in operations {
        // The token embeddings are read by row and never reach the device.
        if operation.kind() != &OperationKind::Embedding {
            needed.extend(operation.required_weight_groups());
        }
        if let Some(groups) = operation.routed_weight_groups() {
            experts.extend(groups.candidates());
        }
    }
    let fixed: u64 = needed.iter().map(|id| group_bytes(plan, *id)).sum();
    let fixed_taken: u64 = needed.iter().map(|id| taken(*id)).sum();
    let expert = experts.iter().map(|id| group_bytes(plan, *id)).max();
    let expert = expert.expect("a plan with experts");
    let expert_taken = experts.iter().map(|id| taken(*id)).max().expect("experts");
    for step in 0..200 {
        let available = fixed_taken + step * expert_taken / 4;
        let store = ok(device_weight_bytes_within(plan, draft, available, page));
        let held = store
            .checked_sub(fixed)
            .expect("room for the fixed weights")
            / expert;
        assert_eq!(held, step / 4, "experts at {available} bytes");
        assert!(fixed_taken + held * expert_taken <= available);
    }
}

#[test]
fn a_full_device_store_fits_with_its_rounding() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    assert_a_full_store_fits(&t.plan(&index), false);
}

/// The groups of a draft head count only when it drafts.
#[test]
fn a_full_device_store_fits_with_and_without_drafting() {
    let fixture = draft_fixture(8);
    let (runtime, _) = runtime(&fixture.root, BIG, ReferenceFaultPlan::new());
    assert!(runtime.plan().has_draft());
    for draft in [false, true] {
        assert_a_full_store_fits(runtime.plan(), draft);
    }
}
