use std::collections::BTreeSet;

use atlas_core::{OperationKind, RoutingPlan};
use atlas_runtime::host_staging_bytes;
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::latent_fixture::ok;

fn group_bytes(plan: &atlas_core::ModelPlan, id: atlas_core::WeightGroupId) -> u64 {
    let group = plan.weight_group(id).expect("group in plan");
    group
        .members()
        .map(|member| {
            let tensor = plan.tensor(member.tensor()).expect("tensor in plan");
            let bits = tensor.shape().iter().product::<u64>()
                * u64::from(tensor.stored_dtype().bits_per_element());
            bits.div_ceil(8)
        })
        .sum()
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
