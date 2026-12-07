use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub fn resolve_selected_weights(
        &mut self,
        operation_index: usize,
        execution: ExecutionContext,
        layer: u32,
        selection: ExpertSelection,
        work: crate::SelectedWeightWork,
    ) -> WeightResolutionOutcome {
        let initial_source = work.initial_source();
        let started = Instant::now();
        let before = self.weights.device_store.quarantined_bytes();
        let mut measurements = PreparationMeasurements::default();
        let group = selection.group();
        let result = self.resolve_selected_group(
            operation_index,
            execution,
            layer,
            selection,
            work,
            &mut measurements,
        );
        // The read-ahead wait belongs to the group loaded from storage that
        // blocked for it; each group takes what accumulated since the last.
        let prefetch_nanoseconds = if work == crate::SelectedWeightWork::LoadAndTransfer {
            self.payloads.prefetch.take_nanoseconds()
        } else {
            0
        };
        // The group's reads are awaited inside the resolution above, so the
        // elapsed time already covers the blocked part of the read-ahead; adding
        // `prefetch_nanoseconds` here would count it twice.
        measurements.preparation_nanoseconds = started
            .elapsed()
            .as_nanos()
            .saturating_sub(measurements.synchronization_nanoseconds);
        crate::observability::add_time(
            &mut measurements.payload_wait_nanoseconds,
            prefetch_nanoseconds,
            &mut measurements.measurement_saturated,
        );
        let quarantined_bytes = self
            .weights
            .device_store
            .quarantined_bytes()
            .saturating_sub(before);
        let resolution = match &result {
            Ok(()) => ResolutionResult::Ready,
            Err(
                RuntimeError::InsufficientDeviceCapacity { .. }
                | RuntimeError::InsufficientHostCapacity { .. },
            ) => ResolutionResult::CapacityRefused,
            Err(_) => ResolutionResult::Failed,
        };
        let cleanup = if quarantined_bytes != 0 {
            CleanupStatus::Quarantined
        } else if result.as_ref().err().is_some_and(cleanup_failed) {
            CleanupStatus::Failed
        } else if result.is_err() && measurements.h2d_bytes_attempted != 0 {
            CleanupStatus::Released
        } else {
            CleanupStatus::NotNeeded
        };
        let observation = WeightResolution {
            execution,
            operation_index,
            layer,
            selection,
            initial_source,
            movement: initial_source.movement(),
            measurements,
            host_bytes_retained: match self.weights.host_store.group(group) {
                Some(v) => v.byte_len(),
                None => 0,
            },
            device_ready: result.is_ok()
                && self
                    .weights
                    .residency
                    .state(group)
                    .is_some_and(|s| s.device() == TierState::Resident),
            device: self.device_memory.device().id(),
            result: resolution,
            cleanup,
            quarantined_bytes,
        };
        WeightResolutionOutcome {
            observation,
            result,
        }
    }
    fn resolve_selected_group(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        layer: u32,
        selection: ExpertSelection,
        work: crate::SelectedWeightWork,
        measurements: &mut PreparationMeasurements,
    ) -> Result<(), RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) if v.kind() == &OperationKind::SparseExperts { layer } => v,
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        if !op
            .routed_weight_groups()
            .is_some_and(|r| r.candidates().any(|id| id == selection.group()))
        {
            return Err(RuntimeError::RoutingContract { operation });
        }
        let group = selection.group();
        let state = match self.weights.residency.state(group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let snapshot_matches = matches!(
            (work, state.host(), state.device()),
            (
                crate::SelectedWeightWork::ValidateDeviceResident,
                _,
                TierState::Resident
            ) | (
                crate::SelectedWeightWork::TransferHostToDevice,
                TierState::Resident,
                TierState::Absent
            ) | (
                crate::SelectedWeightWork::LoadAndTransfer,
                TierState::Absent,
                TierState::Absent
            )
        );
        if !snapshot_matches {
            return Err(RuntimeError::SelectedPreparationStateChanged {
                group,
                expected: work,
            });
        }
        if work == crate::SelectedWeightWork::LoadAndTransfer {
            match self.ensure_weight_group(Tier::Host, group, operation, execution, measurements) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        match self.ensure_weight_group(Tier::Device, group, operation, execution, measurements) {
            Ok(_) => Ok(()),
            Err(e) => Err(e),
        }
    }
}
