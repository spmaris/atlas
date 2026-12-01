use super::*;

impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + BlockScaledFp8LinearBackend
        + SiluExecutionBackend
        + MultiplyExecutionBackend
        + ScaleExecutionBackend
        + ResidualExecutionBackend
        + ActivationQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
    B: atlas_backend::PackedF4ExecutionBackend,
{
    pub(super) fn accumulate_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        contribution: ActivationId,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        match slots[5] {
            None => {
                slots[0] = None;
                slots[5] = Some(contribution);
                Ok(())
            }
            Some(acc) => {
                let next = match self.expert_intermediate(
                    op,
                    e,
                    Work::Add(acc, contribution, p.hidden_size()),
                    false,
                    slots,
                    1,
                    m,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                for index in [0, 5] {
                    match self.retire_expert(slots, index) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                slots[1] = None;
                slots[5] = Some(next);
                Ok(())
            }
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "explicit checked plan, execution context, selection and temporary ownership"
    )]
    pub(super) fn build_contribution(
        &mut self,
        op: usize,
        e: ExecutionContext,
        p: ExpertPlan,
        input: ActivationId,
        group: WeightGroupId,
        scale: Option<f32>,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let h = p.hidden_size();
        let n = p.intermediate_size();
        // Under a quantized-input policy every projection reads a quantized copy of its
        // input and returns BF16, and the routing-weighted (or, for the shared expert,
        // plain) product is rounded to BF16 before the down projection quantizes it.
        let qat = self.qat_mode();
        let quantized = qat.is_some();
        let rounds = qat.is_some_and(|mode| mode.bf16);
        if quantized
            && scale.is_some()
            && p.weight_placement() != RoutingWeightPlacement::BeforeDown
        {
            // The reference weights the activation before the down projection only.
            return Err(contract(op));
        }
        macro_rules! quantize {
            ($source:expr, $columns:expr) => {
                match qat {
                    Some(mode) => match self.expert_intermediate(
                        op,
                        e,
                        Work::Quantize($source, $columns, mode.activation_block),
                        false,
                        slots,
                        QUANTIZED_SLOT,
                        m,
                    ) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    },
                    None => $source,
                }
            };
        }
        let projection_input = quantize!(input, h);
        for (i, role) in [TensorRole::ExpertGateWeight, TensorRole::ExpertUpWeight]
            .into_iter()
            .enumerate()
        {
            let w = Work::Project {
                group,
                role,
                input: projection_input,
                columns: h,
                rows: n,
                quantized,
            };
            match self.expert_intermediate(op, e, w, rounds, slots, i, m) {
                Ok(_) => {}
                Err(e) => return Err(e),
            }
        }
        match self.retire_expert(slots, QUANTIZED_SLOT) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let gate = match slots[0] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let up = match slots[1] {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let silu = match self.expert_intermediate(
            op,
            e,
            Work::Silu(gate, n, p.clamp_limit()),
            false,
            slots,
            2,
            m,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let product = match self.expert_intermediate(
            op,
            e,
            Work::Multiply(silu, up, n, p.clamp_limit()),
            rounds && scale.is_none(),
            slots,
            3,
            m,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in [1, 2] {
            match self.retire_expert(slots, i) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let down = |source: ActivationId| Work::Project {
            group,
            role: TensorRole::ExpertDownWeight,
            input: source,
            columns: n,
            rows: h,
            quantized,
        };
        let scale = match scale {
            Some(v) => v,
            None => {
                let down_input = quantize!(product, n);
                let result =
                    match self.expert_intermediate(op, e, down(down_input), rounds, slots, 0, m) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                for i in [3, QUANTIZED_SLOT] {
                    match self.retire_expert(slots, i) {
                        Ok(()) => {}
                        Err(e) => return Err(e),
                    }
                }
                return Ok(result);
            }
        };
        let first = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => Work::Scale(product, n, scale),
            RoutingWeightPlacement::AfterDown => down(product),
        };
        let mid = match self.expert_intermediate(op, e, first, rounds, slots, 4, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_expert(slots, 3) {
            Ok(()) => {}
            Err(e) => return Err(e),
        };
        let (last, last_rounds) = match p.weight_placement() {
            RoutingWeightPlacement::BeforeDown => {
                let down_input = quantize!(mid, n);
                (down(down_input), rounds)
            }
            RoutingWeightPlacement::AfterDown => (Work::Scale(mid, h, scale), false),
        };
        let result = match self.expert_intermediate(op, e, last, last_rounds, slots, 0, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for i in [4, QUANTIZED_SLOT] {
            match self.retire_expert(slots, i) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(result)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "explicit execution context, work, rounding, temporary ownership and measurements"
    )]
    fn expert_intermediate(
        &mut self,
        op: usize,
        e: ExecutionContext,
        work: Work,
        round: bool,
        slots: &mut [Option<ActivationId>; EXPERT_SLOTS],
        index: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_expert(op, e, work, round, m) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_expert(op, e, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[index] = Some(id);
        Ok(id)
    }
}
