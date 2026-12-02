use super::*;

impl<B> Runtime<B>
where
    B: LinearExecutionBackend
        + RmsNormalizationExecutionBackend
        + RotaryExecutionBackend
        + SingleTokenAttentionExecutionBackend
        + PrefixAttentionExecutionBackend
        + ResidualExecutionBackend
        + BlockScaledFp8LinearBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + LinearExecutionBackend
        + CompressorPoolExecutionBackend
        + DeviceCopyExecutionBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::BoundedF32ReadbackBackend,
{
    pub(super) fn execute_attention_prefix(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        if let Some(AttentionPlan::LatentSink(_)) = self
            .plan
            .operations()
            .get(operation)
            .and_then(|o| o.attention())
        {
            if let OperationInput::ActivationWithKvCaches { .. } = input {
                return self.execute_compressor_latent_attention(operation, input, measurements);
            }
            if let OperationInput::ActivationWithKvCache { kv_cache, .. } = input {
                return self.execute_cached_latent_attention(
                    operation,
                    input,
                    kv_cache,
                    measurements,
                );
            }
            return self.execute_latent_attention(operation, input, measurements);
        }
        if let OperationInput::ActivationWithKvCache { kv_cache, .. } = input {
            return self.execute_cached_attention(operation, input, kv_cache, measurements);
        }
        let checked = match self.validate_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut slots = [None; 8];
        let execution = input.execution();
        let result =
            self.build_attention_prefix(operation, execution, &checked, &mut slots, measurements);
        let pending = match result {
            Ok(v) => v,
            Err(primary) => {
                return Err(match self.drain_attention(&mut slots, Some(primary)) {
                    Some(e) => e,
                    None => contract(operation),
                });
            }
        };
        match self.drain_attention(&mut slots, None) {
            None => {}
            Some(primary) => {
                return Err(self.discard_attention(operation, execution, pending, primary));
            }
        }
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, checked.plan.hidden_size()],
            byte_len: checked.plan.hidden_size() * 4,
        })
    }

    fn build_attention_prefix(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        slots: &mut [Option<ActivationId>; 8],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        // Slots are fixed and populated immediately after each atomic publication.
        // The original input never enters this ownership set.
        let norm = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Normalize(c.input),
            slots,
            0,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let q = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 1),
            slots,
            1,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let k = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 2),
            slots,
            2,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let v = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(norm, 3),
            slots,
            3,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 0) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rq = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Rotate(q),
            slots,
            4,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 1) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let rk = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Rotate(k),
            slots,
            5,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 2) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let context = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Attend(rq, rk, v),
            slots,
            6,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        for index in [3, 4, 5] {
            match self.retire_attention(slots, index) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        let projection = match self.attention_intermediate(
            operation,
            execution,
            c,
            Work::Project(context, 4),
            slots,
            7,
            measurements,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        match self.retire_attention(slots, 6) {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        self.stage_attention(
            operation,
            execution,
            c,
            Work::Residual(c.input, projection),
            measurements,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit bounded output ownership and caller-owned numerical measurements are separate contracts"
    )]
    pub(super) fn attention_intermediate(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedAttention,
        work: Work,
        slots: &mut [Option<ActivationId>; 8],
        index: usize,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_attention(operation, execution, c, work, measurements) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let id = match self.publish_attention(operation, execution, pending) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        slots[index] = Some(id);
        Ok(id)
    }
}
