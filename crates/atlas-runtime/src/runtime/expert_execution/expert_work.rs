use super::*;
use atlas_core::{Fp8BlockEdge, TensorSpec};

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    pub(super) fn publish_expert(
        &mut self,
        op: usize,
        e: ExecutionContext,
        pending: Pending<B::Allocation>,
    ) -> Result<ActivationId, RuntimeError> {
        let id = pending.id;
        match self.activation_store.commit(id, pending.staged) {
            Ok(()) => Ok(id),
            Err(failure) => {
                let (source, staged) = failure.into_parts();
                Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    id,
                    staged,
                    RuntimeError::ActivationStore {
                        activation: id,
                        source,
                    },
                    e,
                    op,
                ))
            }
        }
    }

    pub(super) fn stage_expert(
        &mut self,
        op: usize,
        e: ExecutionContext,
        work: Work,
        round: bool,
        m: &mut ExpertMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let width = work.width();
        let bytes = match width.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let mut reserved = self.activation_store.reserve(bytes);
        if matches!(reserved, Err(ActivationStoreError::CapacityExceeded { .. }))
            && self.activation_store.retiring_bytes() > 0
        {
            // Retiring bytes still count against capacity: one barrier frees
            // them, then the reservation is retried once.
            match self.flush_deferred(op, m) {
                Ok(()) => reserved = self.activation_store.reserve(bytes),
                Err(error) => return Err(error),
            }
        }
        let id = match reserved {
            Ok(v) => v,
            Err(ActivationStoreError::CapacityExceeded { .. }) => {
                return Err(RuntimeError::InsufficientActivationCapacity {
                    required: bytes,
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
        let allocation = match self.device_memory.allocate_device_bytes(bytes) {
            Ok(v) => v,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    id,
                    RuntimeError::ActivationAllocation {
                        activation: id,
                        source,
                    },
                ));
            }
        };
        let mut staged = StagedDeviceActivation::new(
            id,
            StoredDType::F32,
            vec![1, width],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        crate::observability::add(&mut m.allocated_outputs, 1, &mut m.measurement_saturated);
        staged.push_allocation(allocation, bytes);
        match self.execute_expert_work(op, work, round, &mut staged, m) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => Err(cleanup_staged_activation(
                &mut self.activation_store,
                &mut self.device_memory,
                id,
                staged,
                primary,
                e,
                op,
            )),
        }
    }

    fn execute_expert_quantize(
        &mut self,
        op: usize,
        input: ActivationId,
        columns: u64,
        block: u64,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let defer = self.defers_expert_wait(op);
        let device = self.device_memory.device().id();
        let x = match view(&self.activation_store, input, columns, device, op) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let allocation = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let mut timing = Timing {
            execution: &mut m.execution_nanoseconds,
            synchronization: &mut m.synchronization_nanoseconds,
            saturated: &mut m.measurement_saturated,
            defer: false,
        };
        let quantized = if defer {
            quantize_activation_unsynchronized(
                &mut self.device_memory,
                x,
                columns,
                block,
                allocation,
                &mut timing,
            )
        } else {
            quantize_activation(
                &mut self.device_memory,
                x,
                columns,
                block,
                allocation,
                &mut timing,
            )
        };
        match quantized {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(backend(op, phase, source))
            }
        }
    }

    fn execute_expert_work(
        &mut self,
        op: usize,
        work: Work,
        round: bool,
        staged: &mut StagedDeviceActivation<B::Allocation>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        if let Work::Quantize(input, columns, block) = work {
            return self.execute_expert_quantize(op, input, columns, block, staged, m);
        }
        let device = self.device_memory.device().id();
        let av = |id, n| view(&self.activation_store, id, n, device, op);
        let allocation = match staged.allocation_mut(0) {
            Some(v) => v,
            None => return Err(contract(op)),
        };
        let output = match DeviceAllocationViewMut::new(&mut *allocation, 0, work.width() * 4) {
            Ok(v) => v,
            Err(err) => return Err(backend(op, Phase::Execute, err)),
        };
        let start = Instant::now();
        let mut projection = ProjectionKind::Dense;
        let result = match work {
            Work::Quantize(..) => return Err(contract(op)),
            Work::Project {
                group,
                role,
                input,
                columns,
                rows,
                quantized,
            } => {
                let g = match self.plan.weight_group(group) {
                    Some(v) => v,
                    None => return Err(contract(op)),
                };
                let id = match g.members().find(|m| m.role() == role) {
                    Some(v) => v.tensor(),
                    None => return Err(contract(op)),
                };
                let spec = match self.plan.tensor(id) {
                    Some(v) => v,
                    None => return Err(contract(op)),
                };
                let (x, activation_scales, block) = if quantized {
                    let block = match self.qat_mode() {
                        Some(mode) => mode.activation_block,
                        None => return Err(contract(op)),
                    };
                    match quantized_views(&self.activation_store, input, columns, block, device, op)
                    {
                        Ok((values, scales)) => (values, Some(scales), block),
                        Err(e) => return Err(e),
                    }
                } else {
                    match av(input, columns) {
                        Ok(v) => (v, None, 0),
                        Err(e) => return Err(e),
                    }
                };
                let w = match weight(&self.weights.device_store, group, id, op) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                if spec.packed_layout().is_some() {
                    projection = ProjectionKind::PackedF4;
                    let scale_id = match spec.quantization().and_then(|q| q.scale()) {
                        Some(v) => v,
                        None => return Err(contract(op)),
                    };
                    let scales = match weight(&self.weights.device_store, group, scale_id, op) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    let geometry = match atlas_backend::PackedF4Geometry::new(columns, rows) {
                        Ok(v) => v,
                        Err(e) => return Err(backend(op, Phase::Execute, e)),
                    };
                    match activation_scales {
                        Some(a) => self
                            .device_memory
                            .execute_packed_f4_with_activation_scales_to_f32(
                                x, a, block, w, scales, geometry, output,
                            ),
                        None => self
                            .device_memory
                            .execute_packed_f4_to_f32(x, w, scales, geometry, output),
                    }
                } else if spec.stored_dtype() == StoredDType::F8E4M3 {
                    projection = ProjectionKind::BlockScaledFp8;
                    let scale_id = match spec.quantization().and_then(|q| q.scale()) {
                        Some(v) => v,
                        None => return Err(contract(op)),
                    };
                    let scales = match weight(&self.weights.device_store, group, scale_id, op) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    let geometry = match fp8_geometry(op, spec, columns, rows) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    match activation_scales {
                        Some(a) => self
                            .device_memory
                            .execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                                x, a, w, scales, geometry, output,
                            ),
                        None => self
                            .device_memory
                            .execute_block_scaled_fp8_linear_to_f32(x, w, scales, geometry, output),
                    }
                } else {
                    match activation_scales {
                        // Per 128 columns, as the reference scales its FP8 products.
                        Some(a) if block == 128 => self
                            .device_memory
                            .execute_linear_with_activation_scales_to_f32(
                                x,
                                a,
                                w,
                                columns,
                                rows,
                                spec.stored_dtype(),
                                output,
                            ),
                        Some(_) => return Err(contract(op)),
                        None => self.device_memory.execute_linear_to_f32(
                            x,
                            w,
                            columns,
                            rows,
                            spec.stored_dtype(),
                            output,
                        ),
                    }
                }
            }
            Work::GatedProduct(gate, up, n, limit, scale) => {
                let gate = match av(gate, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let up = match av(up, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory
                    .execute_gated_product(gate, up, n, limit, scale, output)
            }
            Work::Scale(id, n, scale) => {
                let x = match av(id, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_scale(x, n, scale, output)
            }
            Work::Add(l, r, n) => {
                let l = match av(l, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                let r = match av(r, n) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                self.device_memory.execute_residual_add(l, r, n, output)
            }
        };
        crate::observability::add_time(
            &mut m.execution_nanoseconds,
            start.elapsed().as_nanos(),
            &mut m.measurement_saturated,
        );
        match result {
            Ok(()) => {}
            Err(err) => return Err(backend(op, Phase::Execute, err)),
        };
        let defer = self.defers_expert_wait(op);
        let start = Instant::now();
        let sync = match work {
            _ if defer => Ok(()),
            Work::Quantize(..) => self.device_memory.wait(),
            Work::Project { .. } => match projection {
                ProjectionKind::PackedF4 => self.device_memory.wait(),
                ProjectionKind::BlockScaledFp8 => self.device_memory.wait(),
                ProjectionKind::Dense => self.device_memory.wait(),
            },
            Work::GatedProduct(..) => self.device_memory.wait(),
            Work::Scale(..) => self.device_memory.wait(),
            Work::Add(..) => self.device_memory.wait(),
        };
        crate::observability::add_time(
            &mut m.synchronization_nanoseconds,
            start.elapsed().as_nanos(),
            &mut m.measurement_saturated,
        );
        match sync {
            Ok(()) => {}
            Err(err) => return Err(backend(op, Phase::Synchronize, err)),
        }
        if !round {
            return Ok(());
        }
        let mut timing = Timing {
            execution: &mut m.execution_nanoseconds,
            synchronization: &mut m.synchronization_nanoseconds,
            saturated: &mut m.measurement_saturated,
            defer: false,
        };
        let rounded = if defer {
            round_bf16_unsynchronized(
                &mut self.device_memory,
                allocation,
                0,
                work.width(),
                &mut timing,
            )
        } else {
            round_bf16_in_place(
                &mut self.device_memory,
                allocation,
                0,
                work.width(),
                &mut timing,
            )
        };
        match rounded {
            Ok(()) => Ok(()),
            Err(failure) => {
                let (phase, source) = failure.into_parts();
                Err(backend(op, phase, source))
            }
        }
    }
}

/// The product over the FP8 matrix `spec` in the scale blocks it declares.
fn fp8_geometry(
    op: usize,
    spec: &TensorSpec,
    columns: u64,
    rows: u64,
) -> Result<BlockScaledFp8Geometry, RuntimeError> {
    let block = spec
        .quantization()
        .map(|quantization| quantization.block_size());
    let edge = match block.and_then(Fp8BlockEdge::from_block) {
        Some(value) => value,
        None => return Err(contract(op)),
    };
    match BlockScaledFp8Geometry::with_block_edge(columns, rows, edge) {
        Ok(value) => Ok(value),
        Err(e) => Err(backend(op, Phase::Execute, e)),
    }
}
