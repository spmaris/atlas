//! The contributions one early step keeps until all of them are launched, and
//! their addition.

use super::*;

/// The expert stage of one step and what it holds while its groups arrive.
pub(super) struct EarlyStage {
    pub(super) operation: usize,
    pub(super) execution: ExecutionContext,
    pub(super) plan: ExpertPlan,
    pub(super) layer: u32,
    pub(super) input: ActivationId,
    /// The selections by candidate ordinal.
    pub(super) ordered: Vec<(usize, ExpertSelection)>,
    /// One contribution per entry of `ordered`, then the shared one. A
    /// contribution is here or in `slots`, never both.
    pub(super) kept: Vec<Option<ActivationId>>,
    pub(super) slots: [Option<ActivationId>; EXPERT_SLOTS],
}

impl<B: ModelBackend> Runtime<B> {
    /// Checks everything of the stage that does not wait for a routed group.
    pub(super) fn begin_early_stage(
        &self,
        operation: usize,
        execution: ExecutionContext,
        input: ActivationId,
        decision: &RoutingDecision,
    ) -> Result<EarlyStage, RuntimeError> {
        let row = OperationInput::Activation {
            execution,
            activation: input,
        };
        let (plan, layer, input) = match self.validate_expert_decision(operation, row, decision) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        if let Some(shared) = plan.shared_group() {
            match self.validate_expert_group(operation, plan, shared, true) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let ordered = match self.ordered_selections(operation, decision) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let kept = vec![None; ordered.len() + 1];
        Ok(EarlyStage {
            operation,
            execution,
            plan,
            layer,
            input,
            ordered,
            kept,
            slots: [None; EXPERT_SLOTS],
        })
    }

    pub(super) fn keep_selected(
        &mut self,
        stage: &mut EarlyStage,
        group: WeightGroupId,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let op = stage.operation;
        let found = stage
            .ordered
            .iter()
            .position(|(_, selection)| selection.group() == group);
        let Some((index, selection)) =
            found.and_then(|index| stage.ordered.get(index).map(|one| (index, *one)))
        else {
            return Err(contract(op));
        };
        let contribution = self.selected_contribution(
            op,
            stage.execution,
            stage.plan,
            stage.layer,
            stage.input,
            selection,
            &mut stage.slots,
            m,
        );
        match contribution {
            Ok(v) => keep(stage, index, v),
            Err(e) => Err(e),
        }
    }

    pub(super) fn keep_shared(
        &mut self,
        stage: &mut EarlyStage,
        shared: WeightGroupId,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let contribution = self.shared_contribution(
            stage.operation,
            stage.execution,
            stage.plan,
            stage.layer,
            stage.input,
            shared,
            &mut stage.slots,
            m,
        );
        match contribution {
            Ok(v) => keep(stage, stage.ordered.len(), v),
            Err(e) => Err(e),
        }
    }

    /// Adds the kept contributions by candidate ordinal, the shared one last,
    /// and stages the final row.
    pub(super) fn add_kept(
        &mut self,
        stage: &mut EarlyStage,
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        #[cfg(test)]
        let mut added = Vec::new();
        for index in 0..stage.kept.len() {
            // Only a stage without a shared expert leaves its last place empty.
            let Some(contribution) = stage.kept[index].take() else {
                if index == stage.ordered.len() && stage.plan.shared_group().is_none() {
                    continue;
                }
                return Err(contract(stage.operation));
            };
            stage.slots[0] = Some(contribution);
            #[cfg(test)]
            added.push(index);
            match self.accumulate_contribution(
                stage.operation,
                stage.execution,
                stage.plan,
                contribution,
                &mut stage.slots,
                m,
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        #[cfg(test)]
        self.stage_sync.early_stages.push(added);
        self.final_expert_row(
            stage.operation,
            stage.execution,
            stage.plan,
            &stage.slots,
            m,
        )
    }
}

/// Moves the contribution just built out of the working slots.
fn keep(
    stage: &mut EarlyStage,
    index: usize,
    contribution: ActivationId,
) -> Result<(), RuntimeError> {
    match stage.kept.get_mut(index) {
        Some(place) => {
            stage.slots[0] = None;
            *place = Some(contribution);
            Ok(())
        }
        None => Err(contract(stage.operation)),
    }
}
