use super::*;

impl<B> Runtime<B>
where
    B: BlockScaledFp8LinearBackend
        + RmsNormalizationExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + TailRotaryExecutionBackend
        + SinkAttentionExecutionBackend
        + ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend,
{
    pub(super) fn execute_latent_work(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        work: LatentWork,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let device = self.device_memory.device().id();
        let plan = c.plan;
        let group = c.group;
        // Disjoint field borrows: the stores are read while the backend runs.
        let activations = &self.activation_store;
        let weights = &self.device_store;
        let backend_memory = &mut self.device_memory;
        let output = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let span =
            |id: ActivationId, width: u64| row_span(activations, id, width, device, operation);
        let row = |id: ActivationId,
                   width: u64|
         -> Result<DeviceAllocationView<'_, B::Allocation>, RuntimeError> {
            match span(id, width) {
                Ok(s) => view(s, 0, width * 4, operation),
                Err(e) => Err(e),
            }
        };
        // The input of a quantized projection: under a quantized-input policy the
        // activation is the `[width + width / block]` quantized row, whose scales follow
        // the values; otherwise it is the plain `[width]` row.
        let projection_input =
            |id: ActivationId,
             width: u64|
             -> Result<ProjectionSpans<'_, B::Allocation>, RuntimeError> {
                match c.qat {
                    Some(qat) => {
                        let s = match span(id, width + width / qat.activation_block) {
                            Ok(v) => v,
                            Err(e) => return Err(e),
                        };
                        Ok((s, Some((s.0, s.1 + width * 4))))
                    }
                    None => match span(id, width) {
                        Ok(s) => Ok((s, None)),
                        Err(e) => Err(e),
                    },
                }
            };
        let float_weight =
            |tensor: &Located,
             features: u64|
             -> Result<DeviceAllocationView<'_, B::Allocation>, RuntimeError> {
                let element = if tensor.dtype == StoredDType::Bf16 {
                    2
                } else {
                    4
                };
                let bytes = features * element;
                match weight_span(weights, group, tensor.id, bytes, device, operation) {
                    Ok(s) => view(s, 0, bytes, operation),
                    Err(e) => Err(e),
                }
            };
        let execution_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let result = match work {
            LatentWork::Quantize(id, width) => {
                let block = match c.qat {
                    Some(qat) => qat.activation_block,
                    None => return Err(contract(operation)),
                };
                let x = match row(id, width) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                // Quantization synchronizes for itself: nothing else runs for this step.
                let mut timing = Timing {
                    execution: &mut measurements.execution_nanoseconds,
                    synchronization: &mut measurements.synchronization_nanoseconds,
                    saturated: &mut measurements.measurement_saturated,
                };
                return match quantize_activation(
                    backend_memory,
                    x,
                    width,
                    block,
                    output,
                    &mut timing,
                ) {
                    Ok(()) => Ok(()),
                    Err(failure) => {
                        let (phase, source) = failure.into_parts();
                        Err(backend(operation, phase, source))
                    }
                };
            }
            LatentWork::QueryDown(id) | LatentWork::KeyValueDown(id) => {
                let linear = match work {
                    LatentWork::QueryDown(_) => &c.query_down,
                    _ => &c.key_value,
                };
                let (input, scales) = match projection_input(id, plan.hidden_size()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    linear,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::QueryUp(id) => {
                let (input, scales) = match projection_input(id, plan.query_rank()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.query_up,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::OutputDown(id) => {
                // The reference einsum has no activation quantization, in either mode.
                let input = match span(id, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.output_down,
                    input,
                    None,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::OutputUp(id) => {
                let (input, scales) = match projection_input(id, plan.latent_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                fp8_calls(
                    backend_memory,
                    weights,
                    group,
                    device,
                    &c.output_up,
                    input,
                    scales,
                    output,
                    operation,
                    measurements,
                )
            }
            LatentWork::QueryNorm(id) | LatentWork::KeyValueNorm(id) => {
                let (features, norm) = match work {
                    LatentWork::QueryNorm(_) => (plan.query_rank(), &c.query_norm),
                    _ => (plan.head_dimension(), &c.key_value_norm),
                };
                let x = match row(id, features) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match float_weight(norm, features) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, features * 4) {
                    Ok(v) => v,
                    Err(e) => return Err(execution_error(e)),
                };
                let started = Instant::now();
                let r = backend_memory.execute_rms_normalization(
                    x,
                    w,
                    features,
                    norm.dtype,
                    plan.epsilon(),
                    out,
                );
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::HeadNorm(id) => {
                let x = match row(id, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out =
                    match DeviceAllocationViewMut::new(&mut *output, 0, plan.query_width() * 4) {
                        Ok(v) => v,
                        Err(e) => return Err(execution_error(e)),
                    };
                let started = Instant::now();
                let r = backend_memory.execute_unweighted_rms_normalization(x, c.head_norm, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::QueryRotary(id)
            | LatentWork::OutputRotary(id)
            | LatentWork::KeyValueRotary(id) => {
                let (width, geometry) = match work {
                    LatentWork::QueryRotary(_) => (plan.query_width(), c.query_rotary),
                    LatentWork::OutputRotary(_) => (plan.query_width(), c.output_rotary),
                    _ => (plan.head_dimension(), c.key_value_rotary),
                };
                let x = match row(id, width) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out = match DeviceAllocationViewMut::new(&mut *output, 0, width * 4) {
                    Ok(v) => v,
                    Err(e) => return Err(execution_error(e)),
                };
                let started = Instant::now();
                let r = backend_memory.execute_tail_rotary(x, geometry, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
            LatentWork::Attend(q, kv) => {
                let query = match row(q, plan.query_width()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let keys = match row(kv, plan.head_dimension()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let sinks = match float_weight(&c.sink, plan.heads()) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let out =
                    match DeviceAllocationViewMut::new(&mut *output, 0, plan.query_width() * 4) {
                        Ok(v) => v,
                        Err(e) => return Err(execution_error(e)),
                    };
                let started = Instant::now();
                let r = backend_memory.execute_sink_attention(query, keys, sinks, c.attention, out);
                add_execution(measurements, started);
                r.map_err(execution_error)
            }
        };
        match result {
            Ok(()) => {}
            Err(e) => return Err(e),
        }
        let started = Instant::now();
        let sync = match work {
            LatentWork::Quantize(..) => backend_memory.synchronize_activation_quantization(),
            LatentWork::QueryDown(_)
            | LatentWork::QueryUp(_)
            | LatentWork::KeyValueDown(_)
            | LatentWork::OutputDown(_)
            | LatentWork::OutputUp(_) => backend_memory.synchronize_block_scaled_fp8_linear(),
            LatentWork::QueryNorm(_) | LatentWork::KeyValueNorm(_) => {
                backend_memory.synchronize_rms_normalization()
            }
            LatentWork::HeadNorm(_) => backend_memory.synchronize_unweighted_rms_normalization(),
            LatentWork::QueryRotary(_)
            | LatentWork::OutputRotary(_)
            | LatentWork::KeyValueRotary(_) => backend_memory.synchronize_tail_rotary(),
            LatentWork::Attend(..) => backend_memory.synchronize_sink_attention(),
        };
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match sync {
            Ok(()) => {}
            Err(e) => {
                return Err(backend(
                    operation,
                    NumericalExecutionOperation::Synchronize,
                    e,
                ));
            }
        }
        let qat = match c.qat {
            Some(qat) => qat,
            None => return Ok(()),
        };
        // The reference returns BF16 from every projection, norm and rotation here; the
        // weightless head RMS and the sink attention round inside their own kernels.
        let rounds = qat.bf16
            && !matches!(
                work,
                LatentWork::Quantize(..) | LatentWork::HeadNorm(_) | LatentWork::Attend(..)
            );
        if rounds {
            let mut timing = Timing {
                execution: &mut measurements.execution_nanoseconds,
                synchronization: &mut measurements.synchronization_nanoseconds,
                saturated: &mut measurements.measurement_saturated,
            };
            match round_bf16_in_place(backend_memory, output, 0, c.output_width(work), &mut timing)
            {
                Ok(()) => {}
                Err(failure) => {
                    let (phase, source) = failure.into_parts();
                    return Err(backend(operation, phase, source));
                }
            }
        }
        // `kv[..., :-rope_dim]` is fake-quantized after the rotation and its rounding.
        if let (LatentWork::KeyValueRotary(_), Some(geometry)) = (work, c.kv_fake) {
            let span = match DeviceAllocationViewMut::new(output, 0, geometry.bytes()) {
                Ok(v) => v,
                Err(e) => return Err(execution_error(e)),
            };
            let started = Instant::now();
            let executed = backend_memory.execute_kv_fake_quantization(span, geometry);
            add_execution(measurements, started);
            match executed {
                Ok(()) => {}
                Err(e) => return Err(execution_error(e)),
            }
            let started = Instant::now();
            let synchronized = backend_memory.synchronize_kv_fake_quantization();
            crate::observability::add_time(
                &mut measurements.synchronization_nanoseconds,
                started.elapsed().as_nanos(),
                &mut measurements.measurement_saturated,
            );
            match synchronized {
                Ok(()) => {}
                Err(e) => {
                    return Err(backend(
                        operation,
                        NumericalExecutionOperation::Synchronize,
                        e,
                    ));
                }
            }
        }
        Ok(())
    }

    pub(in crate::runtime) fn execute_latent_attention(
        &mut self,
        operation: usize,
        input: OperationInput,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<SchedulerActionOutcome, RuntimeError> {
        let checked = match self.validate_latent_attention(operation, input) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let mut slots = [None; SLOTS];
        let execution = input.execution();
        let result =
            self.build_latent_attention(operation, execution, &checked, &mut slots, measurements);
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
        let hidden = checked.plan.hidden_size();
        Ok(SchedulerActionOutcome::Executed {
            operation_index: operation,
            activation: id,
            logical_dtype: StoredDType::F32,
            shape: [1, hidden],
            byte_len: hidden * 4,
        })
    }
}
