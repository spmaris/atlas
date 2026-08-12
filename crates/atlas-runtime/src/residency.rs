use std::collections::BTreeMap;

use atlas_core::WeightGroupId;

use crate::ResidencyError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BackingState {
    Present,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyTier {
    Host,
    Device,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FailureKind {
    Load,
    Transfer,
    Eviction,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TierFailure {
    tier: ResidencyTier,
    kind: FailureKind,
}

impl TierFailure {
    #[must_use]
    pub const fn new(tier: ResidencyTier, kind: FailureKind) -> Self {
        Self { tier, kind }
    }

    #[must_use]
    pub const fn tier(self) -> ResidencyTier {
        self.tier
    }

    #[must_use]
    pub const fn kind(self) -> FailureKind {
        self.kind
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TierState {
    Absent,
    Loading,
    Resident,
    Evicting,
    Failed(TierFailure),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResidencyState {
    backing: BackingState,
    host: TierState,
    device: TierState,
}

impl ResidencyState {
    #[must_use]
    pub const fn new(backing: BackingState, host: TierState, device: TierState) -> Self {
        Self {
            backing,
            host,
            device,
        }
    }

    #[must_use]
    pub const fn backing(self) -> BackingState {
        self.backing
    }

    #[must_use]
    pub const fn host(self) -> TierState {
        self.host
    }

    #[must_use]
    pub const fn device(self) -> TierState {
        self.device
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyTransition {
    BeginHostLoad,
    CompleteHostLoad,
    BeginDeviceTransfer,
    CompleteDeviceTransfer,
    BeginHostEviction,
    CompleteHostEviction,
    BeginDeviceEviction,
    CompleteDeviceEviction,
    FailHost(FailureKind),
    FailDevice(FailureKind),
    RecoverHost,
    RecoverDevice,
}

pub struct ResidencyManager {
    states: BTreeMap<WeightGroupId, ResidencyState>,
}

impl ResidencyManager {
    #[must_use]
    pub fn new(groups: impl IntoIterator<Item = WeightGroupId>) -> Self {
        let initial =
            ResidencyState::new(BackingState::Present, TierState::Absent, TierState::Absent);
        Self {
            states: groups.into_iter().map(|group| (group, initial)).collect(),
        }
    }

    #[must_use]
    pub fn state(&self, group: WeightGroupId) -> Option<ResidencyState> {
        self.states.get(&group).copied()
    }

    pub fn apply(
        &mut self,
        group: WeightGroupId,
        transition: ResidencyTransition,
    ) -> Result<(), ResidencyError> {
        let state = match self.states.get(&group).copied() {
            Some(value) => value,
            None => return Err(ResidencyError::UnknownGroup { group }),
        };
        let next = match transition {
            ResidencyTransition::BeginHostLoad if state.host == TierState::Absent => {
                ResidencyState::new(state.backing, TierState::Loading, state.device)
            }
            ResidencyTransition::CompleteHostLoad if state.host == TierState::Loading => {
                ResidencyState::new(state.backing, TierState::Resident, state.device)
            }
            ResidencyTransition::BeginDeviceTransfer
                if state.host == TierState::Resident && state.device == TierState::Absent =>
            {
                ResidencyState::new(state.backing, state.host, TierState::Loading)
            }
            ResidencyTransition::CompleteDeviceTransfer
                if state.host == TierState::Resident && state.device == TierState::Loading =>
            {
                ResidencyState::new(state.backing, state.host, TierState::Resident)
            }
            ResidencyTransition::BeginHostEviction
                if state.host == TierState::Resident
                    && matches!(
                        state.device,
                        TierState::Absent | TierState::Resident | TierState::Failed(_)
                    ) =>
            {
                ResidencyState::new(state.backing, TierState::Evicting, state.device)
            }
            ResidencyTransition::CompleteHostEviction if state.host == TierState::Evicting => {
                ResidencyState::new(state.backing, TierState::Absent, state.device)
            }
            ResidencyTransition::BeginDeviceEviction if state.device == TierState::Resident => {
                ResidencyState::new(state.backing, state.host, TierState::Evicting)
            }
            ResidencyTransition::CompleteDeviceEviction if state.device == TierState::Evicting => {
                ResidencyState::new(state.backing, state.host, TierState::Absent)
            }
            ResidencyTransition::FailHost(FailureKind::Load)
                if state.host == TierState::Loading =>
            {
                ResidencyState::new(
                    state.backing,
                    TierState::Failed(TierFailure::new(ResidencyTier::Host, FailureKind::Load)),
                    state.device,
                )
            }
            ResidencyTransition::FailHost(FailureKind::Eviction)
                if state.host == TierState::Evicting =>
            {
                ResidencyState::new(
                    state.backing,
                    TierState::Failed(TierFailure::new(ResidencyTier::Host, FailureKind::Eviction)),
                    state.device,
                )
            }
            ResidencyTransition::FailDevice(FailureKind::Transfer)
                if state.device == TierState::Loading =>
            {
                ResidencyState::new(
                    state.backing,
                    state.host,
                    TierState::Failed(TierFailure::new(
                        ResidencyTier::Device,
                        FailureKind::Transfer,
                    )),
                )
            }
            ResidencyTransition::FailDevice(FailureKind::Eviction)
                if state.device == TierState::Evicting =>
            {
                ResidencyState::new(
                    state.backing,
                    state.host,
                    TierState::Failed(TierFailure::new(
                        ResidencyTier::Device,
                        FailureKind::Eviction,
                    )),
                )
            }
            ResidencyTransition::RecoverHost if matches!(state.host, TierState::Failed(_)) => {
                ResidencyState::new(state.backing, TierState::Absent, state.device)
            }
            ResidencyTransition::RecoverDevice if matches!(state.device, TierState::Failed(_)) => {
                ResidencyState::new(state.backing, state.host, TierState::Absent)
            }
            _ => {
                return Err(ResidencyError::IllegalTransition {
                    group,
                    state,
                    transition,
                });
            }
        };
        self.states.insert(group, next);
        Ok(())
    }
}
