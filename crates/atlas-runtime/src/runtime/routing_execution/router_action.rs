use super::*;

impl<B: LinearExecutionBackend + RouterScoreReadbackBackend> Runtime<B> {
    pub fn execute_router_scheduler_action(
        &mut self,
        action: SchedulerAction,
        measurements: &mut RoutingMeasurements,
    ) -> Result<RouterActionOutcome, RuntimeError> {
        match action {
            SchedulerAction::EnsureHost {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let result = self.ensure_host_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements.preparation,
                );
                crate::observability::add_time(
                    &mut measurements.preparation.preparation_nanoseconds,
                    started.elapsed().as_nanos(),
                    &mut measurements.preparation.measurement_saturated,
                );
                match result {
                    Ok(v) => Ok(RouterActionOutcome::Prepared(v)),
                    Err(e) => Err(e),
                }
            }
            SchedulerAction::EnsureDevice {
                group,
                operation_index,
                execution,
            } => {
                let started = Instant::now();
                let before = measurements.preparation.synchronization_nanoseconds;
                let result = self.ensure_device_group_measured(
                    group,
                    operation_index,
                    execution,
                    &mut measurements.preparation,
                );
                crate::observability::add_time(
                    &mut measurements.preparation.preparation_nanoseconds,
                    started.elapsed().as_nanos().saturating_sub(
                        measurements.preparation.synchronization_nanoseconds - before,
                    ),
                    &mut measurements.preparation.measurement_saturated,
                );
                match result {
                    Ok(v) => Ok(RouterActionOutcome::Prepared(v)),
                    Err(e) => Err(e),
                }
            }
            SchedulerAction::Execute {
                operation_index,
                input,
            } => match self.compute_routing(operation_index, input, measurements) {
                Ok(v) => Ok(RouterActionOutcome::Routed(v)),
                Err(e) => Err(e),
            },
            SchedulerAction::PrepareSelectedGroup {
                operation_index, ..
            } => Err(RuntimeError::SelectedWeightResolutionRequired {
                operation: operation_index,
            }),
            SchedulerAction::ExecuteRouted {
                operation_index, ..
            } => Err(RuntimeError::RoutedExecutionBackendRequired {
                operation: operation_index,
            }),
        }
    }
    fn compute_routing(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut RoutingMeasurements,
    ) -> Result<RoutingDecision, RuntimeError> {
        if !self.plan.operations().get(operation).is_some_and(|o| {
            matches!(o.kind(), OperationKind::Routing { .. }) && executable_routing(o.routing())
        }) {
            return Err(RuntimeError::RoutingContract { operation });
        }
        let checked = match self.validate_linear(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        // Host-side selection data (bias, hash row) is read and validated before
        // any activation is reserved or allocated: a missing or malformed host
        // tensor, or a token outside the table, then fails without device work.
        let selection = match self.read_selection_data(operation, checked.group, input.execution())
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let count = match usize::try_from(checked.rows) {
            Ok(v) => v,
            Err(_) => return Err(RuntimeError::RoutingContract { operation }),
        };
        let activation = match self.activation_store.reserve(checked.output_bytes) {
            Ok(v) => v,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: checked.output_bytes,
                    available: self.activation_store.available_bytes(),
                });
            }
            Err(source) => {
                return Err(RuntimeError::ActivationStore {
                    activation: ActivationId::new(0),
                    source,
                });
            }
        };
        let mut scores = Vec::new();
        match scores.try_reserve_exact(count) {
            Ok(()) => {}
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::RouterHostAllocation { source },
                ));
            }
        }
        scores.resize(count, 0.);
        let allocation = match self
            .device_memory
            .allocate_device_bytes(checked.output_bytes)
        {
            Ok(v) => v,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            vec![1, checked.rows],
            checked.output_bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, checked.output_bytes),
        );
        staged.push_allocation(allocation, checked.output_bytes);
        let mut numerical = crate::observability::ExecutionMeasurements::default();
        let result = self.execute_staged_linear(operation, &checked, &mut staged, &mut numerical);
        numerical.accumulate(
            &mut measurements.execution_nanoseconds,
            &mut measurements.synchronization_nanoseconds,
            &mut measurements.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(primary) => {
                measurements.score_cleanup_attempted = true;
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    primary,
                    input.execution(),
                    operation,
                ));
            }
        }
        match self.activation_store.commit(activation, staged) {
            Ok(()) => {}
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                measurements.score_cleanup_attempted = true;
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    RuntimeError::ActivationStore { activation, source },
                    input.execution(),
                    operation,
                ));
            }
        }
        let result = self.read_router_activation(operation, activation, &mut scores, measurements);
        measurements.score_cleanup_attempted = true;
        let cleanup = self.evict_activation(activation);
        match (result, cleanup) {
            (Ok(()), Ok(_)) => {}
            (Err(primary), Ok(_)) => return Err(primary),
            (Ok(()), Err(e)) => return Err(e),
            (Err(primary), Err(secondary)) => {
                return Err(RuntimeError::RoutingCleanup {
                    primary: Box::new(primary),
                    secondary: Box::new(secondary),
                });
            }
        }
        let metadata = match self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.routing())
        {
            Some(v) if executable_routing(Some(v)) => v,
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        let decision = match (metadata, &selection) {
            (RoutingPlan::Dense(v), SelectionData::None) => {
                RoutingDecision::from_scores(v, &scores)
            }
            (RoutingPlan::Scored(v), SelectionData::Bias(bias)) => {
                RoutingDecision::from_scored(v, &scores, Some(bias))
            }
            (RoutingPlan::Scored(v), SelectionData::None) => {
                RoutingDecision::from_scored(v, &scores, None)
            }
            (RoutingPlan::Hashed(v), SelectionData::Row(row)) => {
                RoutingDecision::from_hashed(v, input.execution().token_id(), &scores, row)
            }
            _ => return Err(RuntimeError::RoutingContract { operation }),
        };
        match decision {
            Ok(v) => Ok(v),
            Err(source) => Err(RuntimeError::RoutingSelection { operation, source }),
        }
    }
    fn read_selection_data(
        &self,
        operation: usize,
        group: WeightGroupId,
        execution: ExecutionContext,
    ) -> Result<SelectionData, RuntimeError> {
        let routing = match self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.routing())
        {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        match routing {
            RoutingPlan::Scored(v) if v.selection_bias() => {
                let bytes = match self.host_selection_bytes(
                    operation,
                    group,
                    TensorRole::RouterSelectionBias,
                    StoredDType::F32,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let mut bias = Vec::new();
                match bias.try_reserve_exact(bytes.len() / 4) {
                    Ok(()) => {}
                    Err(source) => return Err(RuntimeError::RouterHostAllocation { source }),
                }
                for c in bytes.as_chunks::<4>().0.iter() {
                    bias.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                Ok(SelectionData::Bias(bias))
            }
            RoutingPlan::Hashed(v) => {
                let row_index = match v.row_index(execution.token_id()) {
                    Ok(v) => v,
                    Err(source) => {
                        return Err(RuntimeError::RoutingSelection { operation, source });
                    }
                };
                let bytes = match self.host_selection_bytes(
                    operation,
                    group,
                    TensorRole::RouterHashTable,
                    StoredDType::I64,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let row_bytes = match v.top_k().checked_mul(8) {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let row_ordinal = match usize::try_from(row_index) {
                    Ok(v) => v,
                    Err(_) => return Err(RuntimeError::RoutingContract { operation }),
                };
                let start = match row_ordinal.checked_mul(row_bytes) {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let row = match start
                    .checked_add(row_bytes)
                    .and_then(|end| bytes.get(start..end))
                {
                    Some(v) => v,
                    None => return Err(RuntimeError::RoutingContract { operation }),
                };
                let mut ids = Vec::new();
                match ids.try_reserve_exact(v.top_k()) {
                    Ok(()) => {}
                    Err(source) => return Err(RuntimeError::RouterHostAllocation { source }),
                }
                for c in row.as_chunks::<8>().0.iter() {
                    ids.push(i64::from_le_bytes([
                        c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                    ]));
                }
                // Reject a malformed row now, before any score exists.
                match v.expert_ids(execution.token_id(), &ids) {
                    Ok(_) => Ok(SelectionData::Row(ids)),
                    Err(source) => Err(RuntimeError::RoutingSelection { operation, source }),
                }
            }
            RoutingPlan::Dense(_) | RoutingPlan::Scored(_) => Ok(SelectionData::None),
            RoutingPlan::Unsupported => Err(RuntimeError::RoutingContract { operation }),
        }
    }
    fn host_selection_bytes(
        &self,
        operation: usize,
        group: WeightGroupId,
        role: TensorRole,
        dtype: StoredDType,
    ) -> Result<&[u8], RuntimeError> {
        let expected = match self.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let tensor = match expected.tensors.iter().find(|t| t.role == role) {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        if tensor.stored_dtype != dtype {
            return Err(RuntimeError::RouterHostTensorDType {
                operation,
                tensor: tensor.id,
                expected: dtype,
                actual: tensor.stored_dtype,
            });
        }
        let host_group = match self.host_store.group(group) {
            Some(v) => v,
            None => {
                let host = match self.residency.state(group) {
                    Some(state) => state.host(),
                    None => return Err(RuntimeError::UnknownWeightGroup { group }),
                };
                return Err(RuntimeError::HostStateNotReady { group, host });
            }
        };
        let buffer = match host_group.tensor(tensor.id) {
            Some(v) => v,
            None => {
                return Err(RuntimeError::MissingHostTensor {
                    group,
                    tensor: tensor.id,
                });
            }
        };
        if buffer.byte_len() != tensor.byte_len {
            return Err(RuntimeError::RouterHostTensorLength {
                operation,
                tensor: tensor.id,
                expected: tensor.byte_len,
                actual: buffer.byte_len(),
            });
        }
        Ok(buffer.bytes())
    }
    fn read_router_activation(
        &mut self,
        operation: usize,
        id: ActivationId,
        output: &mut [f32],
        measurements: &mut RoutingMeasurements,
    ) -> Result<(), RuntimeError> {
        let activation = match self.activation_store.activation(id) {
            Some(v) => v,
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        let span = activation.span();
        let allocation = match activation.allocations().get(span.allocation_index()) {
            Some(v) => v.allocation(),
            None => return Err(RuntimeError::RoutingContract { operation }),
        };
        let view = match DeviceAllocationView::new(allocation, span.offset(), span.length()) {
            Ok(v) => v,
            Err(source) => return Err(RuntimeError::RouterReadback { operation, source }),
        };
        crate::observability::add(
            &mut measurements.score_readback_bytes_attempted,
            span.length(),
            &mut measurements.measurement_saturated,
        );
        let started = Instant::now();
        let copy = self.device_memory.read_router_scores(view, output);
        crate::observability::add_time(
            &mut measurements.score_readback_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match copy {
            Ok(()) => crate::observability::add(
                &mut measurements.score_readback_bytes,
                span.length(),
                &mut measurements.measurement_saturated,
            ),
            Err(source) => return Err(RuntimeError::RouterReadback { operation, source }),
        }
        let started = Instant::now();
        let sync = self.device_memory.synchronize_router_score_readback();
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => Ok(()),
            Err(source) => Err(RuntimeError::RouterReadback { operation, source }),
        }
    }
}
