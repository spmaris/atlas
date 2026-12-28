use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{
    DynamicBlockFp8Ue8m0Policy, ExecutionTraceId, ModelPlan, OutputRounding, QuantizedInputPolicy,
    TokenId, WeightGroupId, WeightGroupKind,
};
use atlas_oracle::config::NumericsMode;
use atlas_testkit::deepseek_adapter_fixture::{AdapterTiny, adapter_tiny};
use atlas_testkit::deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram};
use atlas_testkit::ok;

use super::*;
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, GenerationRequest, HostStoreCapacity,
    KvCacheStoreCapacity, RuntimeDeviceCapacity,
};

type Rt = Runtime<ReferenceDeviceMemory>;

const AMPLE: u64 = 1 << 26;
const EVICTING: [WeightEvictionPolicy; 2] = [
    WeightEvictionPolicy::LeastRecentlyUsed,
    WeightEvictionPolicy::DecayedFrequency,
];

pub(in crate::runtime) enum Tiny {
    V4(AdapterTiny),
    /// V4 with quantized expert inputs and BF16 rounding.
    V4Quantized(AdapterTiny),
    V41(EngineTiny),
}

impl Tiny {
    pub(in crate::runtime) fn all() -> [Self; 3] {
        [
            Self::V4(adapter_tiny(1)),
            Self::V4Quantized(adapter_tiny(1)),
            Self::V41(EngineTiny::new(with_engram(exact_config()))),
        ]
    }

    pub(in crate::runtime) const fn name(&self) -> &'static str {
        match self {
            Self::V4(_) => "V4",
            Self::V4Quantized(_) => "V4 quantized",
            Self::V41(_) => "V4.1",
        }
    }

    fn open(&self, stores: [u64; 2], policy: WeightEvictionPolicy) -> Rt {
        self.open_with(stores, 1 << 22, policy)
    }

    /// `activations` is the size of the activation store.
    pub(in crate::runtime) fn open_with(
        &self,
        [host, device]: [u64; 2],
        activations: u64,
        policy: WeightEvictionPolicy,
    ) -> Rt {
        let backend = ReferenceDeviceMemory::with_reported_capacity(1 << 28);
        self.open_on(backend, [host, device], activations, policy)
    }

    pub(in crate::runtime) fn open_on<B: atlas_backend::ModelBackend>(
        &self,
        backend: B,
        [host, device]: [u64; 2],
        activations: u64,
        policy: WeightEvictionPolicy,
    ) -> Runtime<B> {
        let capacity = ok(ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(device),
            ActivationStoreCapacity::new(activations),
        ))
        .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
        let host = HostStoreCapacity::new(host);
        let runtime = match self {
            Self::V4(tiny) => {
                let index = tiny.index();
                let plan = tiny.plan(&index);
                ok(Runtime::new(plan, index, host, capacity, backend))
            }
            Self::V4Quantized(tiny) => {
                let index = tiny.index();
                let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
                    128,
                    64,
                    OutputRounding::Bf16,
                ));
                let policy = QuantizedInputPolicy::DynamicBlockFp8Ue8m0(policy);
                let plan = tiny.plan(&index).with_quantized_input_policy(policy);
                ok(Runtime::new(plan, index, host, capacity, backend))
            }
            Self::V41(tiny) => {
                let plan = tiny.plan(NumericsMode::UpstreamQat);
                let runtime = ok(Runtime::new(plan, tiny.index(), host, capacity, backend));
                ok(runtime.with_token_classes(tiny.token_classes()))
            }
        };
        runtime.with_weight_eviction(policy)
    }
}

/// The decision clock and the eviction key of every routed expert.
pub(in crate::runtime) fn expert_use(runtime: &Rt) -> (u64, Vec<u64>) {
    let eviction = &runtime.weights.eviction;
    let keys = eviction.routed.iter().map(|&one| eviction.order.key(one));
    (runtime.weights.decision_clock(), keys.collect())
}

/// How many experts are kept right now.
pub(in crate::runtime) fn kept_now(runtime: &Rt) -> usize {
    runtime.weights.eviction.kept.groups.len()
}

/// The experts of the first routed layer in candidate order, each with those
/// of the first `rows` decisions of that layer that chose it.
pub(in crate::runtime) fn choosing_rows(
    runtime: &Rt,
    rows: usize,
) -> Vec<(WeightGroupId, Vec<u64>)> {
    let experts = experts(runtime.plan());
    let decisions: Vec<_> = runtime
        .weights
        .eviction
        .decisions
        .iter()
        .filter(|groups| groups.iter().any(|group| experts.contains(group)))
        .take(rows)
        .collect();
    assert_eq!(decisions.len(), rows);
    experts
        .iter()
        .map(|expert| {
            let rows = (0_u64..).zip(&decisions);
            let rows = rows.filter(|(_, one)| one.contains(expert));
            (*expert, rows.map(|(row, _)| row).collect())
        })
        .filter(|(_, rows): &(_, Vec<u64>)| !rows.is_empty())
        .collect()
}

/// The experts of the first routed layer.
fn experts(plan: &ModelPlan) -> Vec<WeightGroupId> {
    let mut routed = plan.operations().iter();
    let routed = routed.find_map(|operation| operation.routed_weight_groups());
    let experts: Vec<WeightGroupId> = routed.map(|r| r.candidates().collect()).unwrap_or_default();
    assert!(experts.len() > 4);
    experts
}

fn load(runtime: &mut Rt, tier: Tier, group: WeightGroupId) -> Result<(), RuntimeError> {
    let execution = atlas_core::ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(0),
        atlas_core::TokenPosition::new(0),
    );
    let mut measurements = crate::PreparationMeasurements::default();
    if tier == Tier::Device {
        let host = runtime.ensure_weight_group(Tier::Host, group, 0, execution, &mut measurements);
        match host {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    let loaded = runtime.ensure_weight_group(tier, group, 0, execution, &mut measurements);
    loaded.map(|_| ())
}

fn resident(runtime: &Rt, tier: Tier, group: WeightGroupId) -> bool {
    match tier {
        Tier::Device => runtime.device_store().group(group).is_some(),
        Tier::Host => runtime.host_store().group(group).is_some(),
    }
}

/// A runtime whose `tier` holds exactly `count` experts, which it does, loaded
/// in order, with the experts of the layer. The other tier is ample.
fn full(tier: Tier, count: usize) -> (Rt, Vec<WeightGroupId>, u64) {
    let tiny = Tiny::V4(adapter_tiny(1));
    let probe = tiny.open([AMPLE, AMPLE], WeightEvictionPolicy::LeastRecentlyUsed);
    let experts = experts(probe.plan());
    let bytes = probe.weights.expected_groups[&experts[0]].byte_len;
    let room = count as u64 * bytes;
    let capacity = match tier {
        Tier::Device => [AMPLE, room],
        Tier::Host => [room, AMPLE],
    };
    let mut runtime = tiny.open(capacity, WeightEvictionPolicy::LeastRecentlyUsed);
    for &group in &experts[..count] {
        ok(load(&mut runtime, tier, group));
    }
    (runtime, experts, bytes)
}

#[test]
fn another_group_leaves_before_a_kept_one() {
    for tier in [Tier::Device, Tier::Host] {
        let (mut runtime, experts, _) = full(tier, 4);
        runtime.weights.keep_for_row(experts[..2].iter().copied());
        assert!(runtime.weights.keeps(tier, experts[0]) && runtime.weights.keeps(tier, experts[1]));
        // Without keeping, the first two would go.
        for (loaded, gone) in [(4, 2), (5, 3)] {
            ok(load(&mut runtime, tier, experts[loaded]));
            assert!(!resident(&runtime, tier, experts[gone]));
            assert!(resident(&runtime, tier, experts[0]) && resident(&runtime, tier, experts[1]));
        }
    }
}

/// Keeps every resident of a tier, beyond the half the runtime itself allows.
fn keep_all(runtime: &mut Rt, groups: &[WeightGroupId], bytes: u64) {
    runtime.weights.clear_kept();
    let kept = &mut runtime.weights.eviction.kept;
    for &group in groups {
        let entry = kept::KeptGroup {
            rows: 1,
            bytes,
            device: true,
            host: true,
        };
        kept.groups.insert(group, entry);
        kept.device_bytes += bytes;
        kept.host_bytes += bytes;
    }
}

#[test]
fn a_load_takes_a_kept_group_when_no_other_is_left_but_never_a_protected_one() {
    for tier in [Tier::Device, Tier::Host] {
        let (mut runtime, experts, bytes) = full(tier, 3);
        keep_all(&mut runtime, &experts[..3], bytes);
        runtime.weights.protect_weight_groups([experts[0]]);
        ok(load(&mut runtime, tier, experts[3]));
        // The order among kept groups is today's: the oldest that is free.
        assert!(resident(&runtime, tier, experts[0]));
        assert!(!resident(&runtime, tier, experts[1]));
        assert!(resident(&runtime, tier, experts[2]));

        keep_all(&mut runtime, &experts, bytes);
        let all = [experts[0], experts[2], experts[3]];
        runtime.weights.protect_weight_groups(all);
        let refused = load(&mut runtime, tier, experts[1]);
        match tier {
            Tier::Device => assert!(matches!(
                refused,
                Err(RuntimeError::InsufficientDeviceCapacity { .. })
            )),
            Tier::Host => assert!(matches!(
                refused,
                Err(RuntimeError::InsufficientHostCapacity { .. })
            )),
        }
        assert!(all.iter().all(|&group| resident(&runtime, tier, group)));
    }
}

/// The full scan, which answers when the index is empty, treats kept groups
/// as the index does.
#[test]
fn the_scan_and_the_index_choose_the_same_victims() {
    for tier in [Tier::Device, Tier::Host] {
        let (mut runtime, experts, bytes) = full(tier, 3);
        for kept in [1, 3] {
            keep_all(&mut runtime, &experts[..kept], bytes);
            let indexed = runtime.weights.choose_victim(tier, experts[4], &[]);
            runtime.weights.eviction.order.clear_indexes();
            let scanned = runtime.weights.choose_victim(tier, experts[4], &[]);
            assert_eq!(indexed, scanned);
            assert_eq!(indexed, Some(experts[kept % 3]));
            for &group in &experts[..3] {
                runtime.weights.eviction.index_resident(tier, group);
            }
        }
    }
}

#[test]
fn reads_ahead_may_count_on_kept_groups_and_early_loads_may_not() {
    let (mut runtime, experts, bytes) = full(Tier::Host, 3);
    keep_all(&mut runtime, &experts[..2], bytes);
    let weights = &mut runtime.weights;
    assert_eq!(weights.host_admission_bound(4 * bytes), 3 * bytes);
    assert!(weights.host_room_beside_kept(bytes));
    assert!(!weights.host_room_beside_kept(bytes + 1));
    weights.protect_weight_groups([experts[2]]);
    assert_eq!(weights.host_admission_bound(4 * bytes), 2 * bytes);
    assert!(!weights.host_room_beside_kept(1));
    assert!(weights.host_room_beside_kept(0));
}

#[test]
fn groups_are_kept_for_every_row_and_in_half_of_a_tier() {
    let (mut runtime, experts, bytes) = full(Tier::Host, 5);
    let weights = &mut runtime.weights;
    let of = |weights: &WeightResidencyOf, tier| -> Vec<bool> {
        let experts = experts[..3].iter();
        experts.map(|&group| weights.keeps(tier, group)).collect()
    };
    weights.keep_for_row(experts[..3].iter().copied());
    weights.keep_for_row([experts[0]]);
    // Two of five experts are within half the store, the third is not.
    assert_eq!(of(weights, Tier::Host), [true, true, false]);
    assert_eq!(of(weights, Tier::Device), [true, true, true]);
    assert_eq!(weights.eviction.kept.host_bytes, 2 * bytes);
    weights.release_kept([experts[0], experts[1]]);
    assert_eq!(of(weights, Tier::Host), [true, false, false]);
    weights.release_kept([experts[0], experts[2], experts[4]]);
    assert!(weights.eviction.kept.groups.is_empty());
    assert!(!weights.eviction.kept.any(Tier::Host) && !weights.eviction.kept.any(Tier::Device));
    weights.keep_for_row([experts[3]]);
    weights.clear_kept();
    assert!(!weights.keeps(Tier::Host, experts[3]));

    // The device store has its own half.
    let (mut on_device, experts, _) = full(Tier::Device, 5);
    on_device.weights.keep_for_row(experts[..3].iter().copied());
    assert_eq!(of(&on_device.weights, Tier::Device), [true, true, false]);
    assert_eq!(of(&on_device.weights, Tier::Host), [true, true, true]);

    // Neither a group that is no expert nor any group without eviction.
    let other: Vec<WeightGroupId> = runtime
        .plan()
        .weight_groups()
        .filter(|group| !matches!(group.kind(), WeightGroupKind::Expert { .. }))
        .map(|group| group.id())
        .collect();
    assert!(!other.is_empty());
    runtime.weights.keep_for_row(other);
    assert!(runtime.weights.eviction.kept.groups.is_empty());
    let mut refusing = runtime.with_weight_eviction(WeightEvictionPolicy::Refuse);
    refusing.weights.keep_for_row([experts[0]]);
    assert!(refusing.weights.eviction.kept.groups.is_empty());
}

type WeightResidencyOf = crate::runtime::weight_residency::WeightResidency<
    <ReferenceDeviceMemory as DeviceMemoryBackend>::Allocation,
>;

/// The host and the device store with room for exactly the experts of one row
/// beside `staying_on_device`, the bytes of the groups that never leave.
pub(in crate::runtime) fn tight_stores(tiny: &Tiny, staying_on_device: u64) -> [u64; 2] {
    let probe = tiny.open([AMPLE, AMPLE], WeightEvictionPolicy::LeastRecentlyUsed);
    let mut most_active = 0;
    let mut fixed = BTreeSet::new();
    for operation in probe.plan().operations() {
        fixed.extend(operation.required_weight_groups());
        if let Some(routed) = operation.routed_weight_groups() {
            most_active = most_active.max(routed.max_active());
        }
    }
    let bytes = |group: &WeightGroupId| probe.weights.expected_groups[group].byte_len;
    let expert = experts(probe.plan()).iter().map(bytes).max().unwrap_or(0);
    // Exactly the experts of one row.
    let room = most_active as u64 * expert;
    let largest = fixed.iter().map(bytes).max().unwrap_or(0);
    // Groups an execution reads from the host never leave it.
    let host_read = crate::runtime::host_staging::host_read_groups(probe.plan());
    let staying: u64 = host_read.iter().map(bytes).sum();
    [staying + largest.max(2 * expert), staying_on_device + room]
}

/// The bytes in the device store that belong to no expert.
pub(in crate::runtime) fn bytes_beside_experts(runtime: &Rt) -> u64 {
    let weights = &runtime.weights;
    let groups = weights.expected_groups.iter();
    groups
        .filter(|(group, _)| !weights.eviction.routed.contains(group))
        .filter(|(group, _)| weights.device_store.group(**group).is_some())
        .map(|(_, expected)| expected.byte_len)
        .sum()
}

/// How many experts are in the device store.
pub(in crate::runtime) fn experts_on_device(runtime: &Rt) -> usize {
    let weights = &runtime.weights;
    let routed = weights.eviction.routed.iter();
    routed
        .filter(|group| weights.device_store.group(**group).is_some())
        .count()
}

/// Whole prompts in stores so small that every expert that could leave is
/// kept: loads fall back to kept experts and the results are those of ample
/// stores.
#[test]
fn prompts_give_equal_results_where_only_kept_experts_can_leave() {
    const LENGTH: u64 = 24;
    let mut fell_back = Vec::new();
    for tiny in Tiny::all() {
        for policy in EVICTING {
            let run = |capacity, lanes, row_by_row| {
                let from = if row_by_row { usize::MAX } else { 2 };
                let runtime = tiny.open(capacity, policy).with_prompt_lanes(lanes);
                let mut runtime = runtime.with_grouped_prompt_rows(from);
                // In a tiny store half of it is too little to keep every expert.
                runtime.weights.eviction.keep_without_limit = true;
                let prompt: Vec<_> = (0..LENGTH)
                    .map(|at| TokenId::new((at * 7 + 3) % 16))
                    .collect();
                // Twice: only the first answer brings the last groups that
                // stay into the device store, and until then it has room.
                let steps = [(); 2].map(|()| {
                    let trace = ExecutionTraceId::new(3);
                    let request = GenerationRequest::from_prompt(trace, prompt.clone(), 3);
                    let outcome = ok(runtime.generate(request.with_logits_digests(true)));
                    let steps = outcome.steps().iter();
                    steps
                        .map(|step| (step.selected_token(), step.logits_digest()))
                        .collect::<Vec<_>>()
                });
                assert!(runtime.weights.eviction.kept.groups.is_empty());
                assert_eq!(runtime.weights.eviction.kept_unreleased, 0);
                let fixed = bytes_beside_experts(&runtime);
                (steps, runtime.weights.eviction.kept_victims, fixed)
            };
            let (expected, none, staying_on_device) = run([AMPLE, AMPLE], 1, true);
            assert_eq!(none, [0, 0]);
            let small = tight_stores(&tiny, staying_on_device);
            let mut fallbacks = [0; 2];
            for lanes in [1, 8, 64] {
                // Grouped rows release an expert as soon as it has run, so a
                // later one finds room without a kept group leaving.
                let (steps, _, _) = run(small, lanes, false);
                assert_eq!(steps, expected, "{lanes} positions grouped");
                let (steps, victims, _) = run(small, lanes, true);
                assert_eq!(steps, expected, "{lanes} positions row by row");
                fallbacks = [0, 1].map(|tier| fallbacks[tier] + victims[tier]);
            }
            fell_back.push((tiny.name(), policy, fallbacks));
        }
    }
    assert!(
        fell_back
            .iter()
            .all(|&(_, _, times)| times.iter().all(|&count| count > 0)),
        "kept experts that left the device and the host store: {fell_back:?}"
    );
}
