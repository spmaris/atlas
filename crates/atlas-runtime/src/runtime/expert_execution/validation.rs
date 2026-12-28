use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Whether every tensor of `group` lies in the device store as the plan says.
    pub(super) fn validate_expert_group(
        &self,
        operation: usize,
        p: ExpertPlan,
        group: WeightGroupId,
        shared: bool,
    ) -> Result<(), RuntimeError> {
        let expected = match self.weights.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let state = match self.weights.residency.state(group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.weights.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: state.device(),
                    source,
                });
            }
        };
        let stored = match self.weights.device_store.group(group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        for t in &expected.tensors {
            let stored_spec = match self.plan.tensor(t.id) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let member = match self
                .plan
                .weight_group(group)
                .and_then(|g| g.members().find(|m| m.tensor() == t.id))
            {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let view = match member.resolve(stored_spec) {
                Ok(v) => v,
                Err(_) => return Err(contract(operation)),
            };
            let spec = view.spec();
            let a = match stored.tensor(t.id) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            if a.role() != t.role
                || a.shape() != t.shape
                || a.stored_dtype() != t.stored_dtype
                || a.byte_len() != t.byte_len
                || a.device_id() != self.device_memory.device().id()
            {
                return Err(contract(operation));
            }
            if matches!(
                t.role,
                TensorRole::ExpertGateWeight
                    | TensorRole::ExpertUpWeight
                    | TensorRole::ExpertDownWeight
            ) {
                let checked = if shared {
                    let scale = spec
                        .quantization()
                        .and_then(|q| q.scale())
                        .and_then(|id| self.plan.tensor(id));
                    p.validate_shared_projection(t.role, spec, scale)
                } else {
                    p.validate_projection(t.role, spec)
                };
                match checked {
                    Ok(()) => {}
                    Err(error) => {
                        tracing::warn!(
                            operation_index = operation,
                            group_id = group.value(),
                            shared_expert = shared,
                            error = ?error,
                            "expert projection violates the plan contract"
                        );
                        return Err(contract(operation));
                    }
                };
            }
            let v = match weight(&self.weights.device_store, group, t.id, operation) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let align = match t.stored_dtype {
                StoredDType::F32 => 4,
                StoredDType::Bf16 | StoredDType::Q8Block32 => 2,
                _ => 1,
            };
            if v.device_id() != self.device_memory.device().id()
                || v.length() != t.byte_len
                || !v.offset().is_multiple_of(align)
            {
                return Err(contract(operation));
            }
        }
        Ok(())
    }

    /// Everything of [`Self::validate_expert_input`] that does not depend on
    /// where the weights are: the operation, the selections and the input row.
    pub(super) fn validate_expert_decision(
        &self,
        operation: usize,
        input: OperationInput,
        decision: &RoutingDecision,
    ) -> Result<(ExpertPlan, u32, ActivationId), RuntimeError> {
        let op = match self.plan.operations().get(operation) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let layer = match op.kind() {
            OperationKind::SparseExperts { layer } => *layer,
            _ => return Err(contract(operation)),
        };
        let p = match op.expert_execution() {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let routed = match op.routed_weight_groups() {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let input = match input {
            OperationInput::Activation { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        if decision.selections().len() == 0 || decision.selections().len() > routed.max_active() {
            return Err(contract(operation));
        }
        for (rank, s) in decision.selections().enumerate() {
            if s.rank() != rank
                || !s.raw_score().is_finite()
                || !routed.candidates().any(|g| g == s.group())
                || decision
                    .selections()
                    .take(rank)
                    .any(|other| other.group() == s.group())
            {
                return Err(contract(operation));
            }
            match routing_weight(p, s) {
                Some(_) => {}
                None => return Err(contract(operation)),
            };
        }
        match view(
            &self.activation_store,
            input,
            p.hidden_size(),
            self.device_memory.device().id(),
            operation,
        ) {
            Ok(_) => Ok((p, layer, input)),
            Err(e) => Err(e),
        }
    }

    pub(super) fn validate_expert_input(
        &self,
        operation: usize,
        input: OperationInput,
        decision: &RoutingDecision,
    ) -> Result<(ExpertPlan, u32, ActivationId), RuntimeError> {
        let (p, layer, activation) = match self.validate_expert_decision(operation, input, decision)
        {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.next_actions(operation, Some(input), Some(decision)) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        for s in decision.selections() {
            match self.validate_expert_group(operation, p, s.group(), false) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        // The shared expert is executed after every routed expert, so it must be
        // as validated and resident as they are before any output is allocated.
        if let Some(shared) = p.shared_group() {
            match self.validate_expert_group(operation, p, shared, true) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok((p, layer, activation))
    }
}
