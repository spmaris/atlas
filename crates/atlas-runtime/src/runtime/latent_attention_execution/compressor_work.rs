use super::*;
use crate::kv_cache_store::KvPlane;

pub(super) fn float_view<'a, A: DeviceAllocation>(
    store: &'a DeviceStore<A>,
    group: WeightGroupId,
    tensor: &Located,
    features: u64,
    (device, operation): (atlas_backend::DeviceId, usize),
) -> Result<DeviceAllocationView<'a, A>, RuntimeError> {
    let element = if tensor.dtype == StoredDType::Bf16 {
        2
    } else {
        4
    };
    let bytes = match features.checked_mul(element) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    match weight_span(store, group, tensor.id, bytes, device, operation) {
        Ok(span) => view(span, 0, bytes, operation),
        Err(e) => Err(e),
    }
}

pub(super) fn row_view<'a, A: DeviceAllocation>(
    store: &'a DeviceActivationStore<A>,
    id: ActivationId,
    width: u64,
    (device, operation): (atlas_backend::DeviceId, usize),
) -> Result<DeviceAllocationView<'a, A>, RuntimeError> {
    let bytes = match width.checked_mul(4) {
        Some(v) => v,
        None => return Err(contract(operation)),
    };
    match row_span(store, id, width, device, operation) {
        Ok(span) => view(span, 0, bytes, operation),
        Err(e) => Err(e),
    }
}

impl CheckedLatentAttention {
    pub(super) fn side(&self, side: Side) -> Option<&CheckedCompressor> {
        match side {
            Side::Main => self.compressor.as_ref(),
            Side::Indexer => self.indexer.as_ref().map(|indexer| &indexer.compressor),
        }
    }

    pub(super) fn compressor_output_width(&self, work: CompressorWork) -> u64 {
        match work {
            CompressorWork::Pool(side, ..) | CompressorWork::Norm(side, _) => {
                match self.side(side) {
                    Some(compressor) => compressor.row,
                    None => 0,
                }
            }
            CompressorWork::Gather(_) => match &self.compressor {
                Some(compressor) => compressor.keys.saturating_mul(self.plan.head_dimension()),
                None => 0,
            },
            CompressorWork::Attend(..) => self.plan.query_width(),
        }
    }
}

impl<B> Runtime<B>
where
    B: BlockScaledFp8LinearBackend
        + RmsNormalizationExecutionBackend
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
    /// Projects this token's normalized row into the pending pre-pool row of one
    /// compressor: the
    /// key-value plane from the compressor's key-value weight, the score plane
    /// from its gate weight. The reference applies no quantization and no
    /// rounding to either.
    pub(super) fn write_pre_pool_rows(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        (side, pre_pool): (Side, KvCacheId),
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let compressor = match c.side(side) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let device = self.device_memory.device().id();
        let hidden = c.plan.hidden_size();
        let projection = match hidden.checked_mul(compressor.width) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        for (tensor, plane) in [
            (&compressor.key_value, KvPlane::Key),
            (&compressor.gate, KvPlane::Value),
        ] {
            let x = match row_view(&self.activation_store, c.input, hidden, (device, operation)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let weights = match float_view(
                &self.device_store,
                c.group,
                tensor,
                projection,
                (device, operation),
            ) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let out = match self.kv_cache_store.pending_row_view_mut(pre_pool, plane) {
                Ok(v) => v,
                Err(e) => return Err(kv_view_error(operation, pre_pool, e)),
            };
            let started = Instant::now();
            let executed = self.device_memory.execute_linear_to_f32(
                x,
                weights,
                hidden,
                compressor.width,
                tensor.dtype,
                out,
            );
            add_execution(measurements, started);
            match executed {
                Ok(()) => {}
                Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
            }
            let started = Instant::now();
            let synchronized = wait_unless_deferred(measurements.defer, || {
                self.device_memory.synchronize_linear_execution()
            });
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

    pub(super) fn execute_compressor_work(
        &mut self,
        operation: usize,
        c: &CheckedLatentAttention,
        work: CompressorWork,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let compressor = match work {
            CompressorWork::Pool(side, ..) | CompressorWork::Norm(side, _) => c.side(side),
            _ => c.compressor.as_ref(),
        };
        let compressor = match compressor {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let plan = c.plan;
        let device = self.device_memory.device().id();
        let at = (device, operation);
        // Disjoint field borrows: the stores are read while the backend runs.
        let activations = &self.activation_store;
        let weights = &self.device_store;
        let kv_store = &self.kv_cache_store;
        let backend_memory = &mut self.device_memory;
        let output = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let execution_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let out_bytes = match c.compressor_output_width(work).checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let out = match DeviceAllocationViewMut::new(&mut *output, 0, out_bytes) {
            Ok(v) => v,
            Err(e) => return Err(execution_error(e)),
        };
        let started = Instant::now();
        let executed = match work {
            CompressorWork::Pool(_, pre_pool, first_row) => {
                let values =
                    match kv_store.pending_plane_range_view(pre_pool, KvPlane::Key, first_row) {
                        Ok(v) => v,
                        Err(e) => return Err(kv_view_error(operation, pre_pool, e)),
                    };
                let scores =
                    match kv_store.pending_plane_range_view(pre_pool, KvPlane::Value, first_row) {
                        Ok(v) => v,
                        Err(e) => return Err(kv_view_error(operation, pre_pool, e)),
                    };
                let (ratio, width) = match compressor.pool {
                    Pool::Plain(pool) => (pool.ratio(), pool.width()),
                    Pool::Overlapped(pool) => (pool.ratio(), compressor.width),
                };
                let elements = match ratio.checked_mul(width) {
                    Some(v) => v,
                    None => return Err(contract(operation)),
                };
                let bias = match float_view(weights, c.group, &compressor.bias, elements, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                match compressor.pool {
                    Pool::Plain(pool) => {
                        backend_memory.execute_compressor_pool(values, scores, bias, pool, out)
                    }
                    Pool::Overlapped(pool) => {
                        // Group 0 has no earlier group; later groups read the
                        // committed rows just before this group's first row.
                        let previous = if first_row == 0 {
                            None
                        } else {
                            let before = first_row - ratio;
                            let previous_values = match kv_store.committed_plane_range_view(
                                pre_pool,
                                KvPlane::Key,
                                before,
                                ratio,
                            ) {
                                Ok(v) => v,
                                Err(e) => return Err(kv_view_error(operation, pre_pool, e)),
                            };
                            let previous_scores = match kv_store.committed_plane_range_view(
                                pre_pool,
                                KvPlane::Value,
                                before,
                                ratio,
                            ) {
                                Ok(v) => v,
                                Err(e) => return Err(kv_view_error(operation, pre_pool, e)),
                            };
                            Some(PreviousPoolGroup {
                                values: previous_values,
                                scores: previous_scores,
                            })
                        };
                        backend_memory.execute_overlapped_compressor_pool(
                            previous, values, scores, bias, pool, out,
                        )
                    }
                }
            }
            CompressorWork::Norm(_, id) => {
                let x = match row_view(activations, id, compressor.row, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let w = match float_view(weights, c.group, &compressor.norm, compressor.row, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                backend_memory.execute_rms_normalization(
                    x,
                    w,
                    compressor.row,
                    compressor.norm.dtype,
                    plan.epsilon(),
                    out,
                )
            }
            CompressorWork::Gather(run) => {
                let window = match kv_store.pending_key_value_rows_view(run.window, run.first_row) {
                    Ok(v) => v,
                    Err(e) => return Err(kv_view_error(operation, run.window, e)),
                };
                let window_bytes = window.length();
                let compressed = match (run.compressed, run.group_first) {
                    (Some(cache), Some(_)) => {
                        match kv_store.pending_key_value_rows_view(cache, 0) {
                            Ok(v) => Some((cache, v)),
                            Err(e) => return Err(kv_view_error(operation, cache, e)),
                        }
                    }
                    (Some(cache), None) if run.committed_compressed > 0 => {
                        match kv_store.committed_rows_view(cache) {
                            Ok(v) => Some((cache, v.into_view())),
                            Err(e) => return Err(kv_view_error(operation, cache, e)),
                        }
                    }
                    _ => None,
                };
                let compressed_bytes = match &compressed {
                    Some((_, v)) => v.length(),
                    None => 0,
                };
                if window_bytes.checked_add(compressed_bytes) != Some(out_bytes) {
                    return Err(contract(operation));
                }
                let copied = match DeviceAllocationViewMut::new(&mut *output, 0, window_bytes) {
                    Ok(destination) => backend_memory.execute_device_copy(window, destination),
                    Err(e) => return Err(execution_error(e)),
                };
                match (copied, compressed) {
                    (Ok(()), Some((_, source))) => {
                        match DeviceAllocationViewMut::new(
                            &mut *output,
                            window_bytes,
                            compressed_bytes,
                        ) {
                            Ok(destination) => {
                                backend_memory.execute_device_copy(source, destination)
                            }
                            Err(e) => return Err(execution_error(e)),
                        }
                    }
                    (copied, _) => copied,
                }
            }
            CompressorWork::Attend(q, keys) => {
                let query = match row_view(activations, q, plan.query_width(), at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let key_width = match plan.head_dimension().checked_mul(compressor.keys) {
                    Some(v) => v,
                    None => return Err(contract(operation)),
                };
                let keys = match row_view(activations, keys, key_width, at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let sinks = match float_view(weights, c.group, &c.sink, plan.heads(), at) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                backend_memory.execute_sink_attention(query, keys, sinks, c.attention, out)
            }
        };
        add_execution(measurements, started);
        match executed {
            Ok(()) => {}
            Err(e) => return Err(execution_error(e)),
        }
        let started = Instant::now();
        let synchronized = wait_unless_deferred(measurements.defer, || match work {
            CompressorWork::Pool(..) => match compressor.pool {
                Pool::Plain(_) => backend_memory.synchronize_compressor_pool(),
                Pool::Overlapped(_) => backend_memory.synchronize_overlapped_compressor_pool(),
            },
            CompressorWork::Norm(..) => backend_memory.synchronize_rms_normalization(),
            CompressorWork::Gather(_) => backend_memory.synchronize_device_copy(),
            CompressorWork::Attend(..) => backend_memory.synchronize_sink_attention(),
        });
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
        Self::finish_latent_output(
            backend_memory,
            operation,
            (c, LatentWork::Compressed(work)),
            (output, 0),
            measurements,
        )
    }
}
