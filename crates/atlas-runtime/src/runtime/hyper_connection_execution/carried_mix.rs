//! Hyper-connections whose `pre` mix comes from the previous sublayer. The
//! coefficients row starts with `pre`, so the state carried from one sublayer
//! to the next is the whole coefficients activation, and the usual mix reads it.
//! The start of the stack is a row whose `pre` is `[1, 0, ..]`.

use super::*;

impl<B> Runtime<B>
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    /// The execution, the streams and the mix `input` asks for. Only the first
    /// stream mix of a delayed plan may come without a carried mix.
    pub(super) fn pre_mix_of(
        &self,
        operation: usize,
        plan: HyperConnectionPlan,
        input: OperationInput,
    ) -> Result<(ExecutionContext, ActivationId, PreMix), RuntimeError> {
        match (plan.pre_mix_timing(), input) {
            (
                PreMixTiming::SameSublayer,
                OperationInput::Activation {
                    execution,
                    activation,
                },
            ) => Ok((execution, activation, PreMix::Own)),
            (
                PreMixTiming::PreviousSublayer,
                OperationInput::Activation {
                    execution,
                    activation,
                },
            ) if self.last_stream_mix_before(operation).is_none() => {
                Ok((execution, activation, PreMix::StackStart))
            }
            (
                PreMixTiming::PreviousSublayer,
                OperationInput::StreamsWithCarriedMix {
                    execution,
                    streams,
                    coefficients,
                },
            ) if self.last_stream_mix_before(operation).is_some() => {
                Ok((execution, streams, PreMix::Carried(coefficients)))
            }
            _ => Err(RuntimeError::StreamContract { operation }),
        }
    }

    fn last_stream_mix_before(&self, operation: usize) -> Option<HyperConnectionPlan> {
        self.plan
            .operations()
            .iter()
            .take(operation)
            .rev()
            .filter(|earlier| matches!(earlier.kind(), OperationKind::StreamMix { .. }))
            .find_map(atlas_core::Operation::hyper_connection)
    }

    pub(super) fn check_carried_mix(
        &self,
        operation: usize,
        pre_mix: PreMix,
        geometry: HyperConnectionGeometry,
    ) -> Result<(), RuntimeError> {
        let carried = match pre_mix {
            PreMix::Carried(id) => id,
            PreMix::Own | PreMix::StackStart => return Ok(()),
        };
        stream_row_view(
            &self.activation_store,
            self.device_memory.device().id(),
            operation,
            carried,
            geometry.coefficient_features(),
        )
        .map(|_| ())
    }

    /// Mixes the streams into one row under `pre_mix`; `own` are the
    /// coefficients this operation computed. A start row lives only as long as
    /// the mix that reads it.
    #[allow(clippy::too_many_arguments, reason = "explicit operation context")]
    pub(super) fn publish_mixed_row(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        streams: ActivationId,
        (pre_mix, own): (PreMix, ActivationId),
        geometry: HyperConnectionGeometry,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<ActivationId, RuntimeError> {
        let (coefficients, start) = match pre_mix {
            PreMix::Own => (own, None),
            PreMix::Carried(id) => (id, None),
            PreMix::StackStart => match self.publish_start_mix(operation, execution, geometry) {
                Ok(id) => (id, Some(id)),
                Err(error) => return Err(error),
            },
        };
        let mixed = self.publish_hyper_connection_mix(
            operation,
            execution,
            streams,
            coefficients,
            geometry,
            exec_ns,
            sync_ns,
            saturated,
        );
        let start = match start {
            Some(id) => id,
            None => return mixed,
        };
        match mixed {
            Ok(mixed) => match self.evict_activation(start) {
                Ok(_) => Ok(mixed),
                Err(error) => Err(self.roll_back_stream_mix(&[mixed], error)),
            },
            Err(primary) => Err(self.roll_back_stream_mix(&[start], primary)),
        }
    }

    fn publish_start_mix(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        geometry: HyperConnectionGeometry,
    ) -> Result<ActivationId, RuntimeError> {
        let width = geometry.coefficient_features();
        let bytes: Vec<u8> = (0..width)
            .flat_map(|index| if index == 0 { 1.0_f32 } else { 0.0 }.to_le_bytes())
            .collect();
        let (id, mut staged) =
            match self.stage_stream_activation(operation, [1, width], geometry.coefficient_bytes())
            {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let written = match staged.allocation_mut(0) {
            Some(allocation) => {
                match (self.device_memory)
                    .populate_device_allocation_from_host(allocation, 0, &bytes)
                {
                    Ok(()) => Ok(()),
                    Err(source) => Err(Self::stream_failure(
                        operation,
                        NumericalExecutionOperation::Execute,
                        source,
                    )),
                }
            }
            None => Err(RuntimeError::StreamContract { operation }),
        };
        match written {
            Ok(()) => {}
            Err(primary) => {
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    id,
                    staged,
                    primary,
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, id, staged) {
            Ok(()) => Ok(id),
            Err(error) => Err(error),
        }
    }

    /// The end of the stack: the streams mixed by the last sublayer's `pre`.
    pub(super) fn execute_carried_collapse(
        &mut self,
        operation: usize,
        input: OperationInput,
        exec_ns: &mut u128,
        sync_ns: &mut u128,
        saturated: &mut bool,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let contract = || RuntimeError::StreamContract { operation };
        match self.refuse_unsupported_operation(operation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let (execution, streams, coefficients) = match input {
            OperationInput::StreamsWithCarriedMix {
                execution,
                streams,
                coefficients,
            } => (execution, streams, coefficients),
            _ => return Err(contract()),
        };
        // The plan guarantees that the last mix has the collapse's geometry.
        let plan = match self.last_stream_mix_before(operation) {
            Some(value) => value,
            None => return Err(contract()),
        };
        let geometry = match HyperConnectionGeometry::new(
            u64::from(plan.streams()),
            plan.hidden(),
            plan.sinkhorn_iterations(),
            plan.norm_eps(),
            plan.hc_eps(),
        ) {
            Ok(value) => value,
            Err(source) => {
                return Err(Self::stream_failure(
                    operation,
                    NumericalExecutionOperation::Execute,
                    source,
                ));
            }
        };
        match self.publish_hyper_connection_mix(
            operation,
            execution,
            streams,
            coefficients,
            geometry,
            exec_ns,
            sync_ns,
            saturated,
        ) {
            Ok(activation) => Ok(SchedulerActionOutcome::Executed {
                operation_index: operation,
                activation,
                logical_dtype: StoredDType::F32,
                shape: [1, geometry.hidden()],
                byte_len: geometry.hidden_bytes(),
            }),
            Err(error) => Err(error),
        }
    }
}
