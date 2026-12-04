use super::*;

pub(super) struct WeightResidency<A> {
    pub(super) residency: ResidencyManager,
    pub(super) host_store: HostStore,
    pub(super) device_store: DeviceStore<A>,
    pub(super) expected_groups: BTreeMap<WeightGroupId, ExpectedWeightGroup>,
    pub(super) eviction: weight_eviction::WeightEvictionState,
}
