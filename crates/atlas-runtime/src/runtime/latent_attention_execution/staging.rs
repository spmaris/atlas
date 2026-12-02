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
    #[allow(
        clippy::too_many_arguments,
        reason = "Explicit bounded output ownership and caller-owned numerical measurements are separate contracts"
    )]
    pub(super) fn latent_intermediate(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        work: LatentWork,
        slots: &mut [Option<ActivationId>],
        index: usize,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let pending = match self.stage_latent(operation, execution, c, work, measurements) {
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

    pub(super) fn stage_latent(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        work: LatentWork,
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let width = c.output_width(work);
        self.stage_activation(operation, execution, width, |this, staged| {
            this.execute_latent_work(operation, c, work, staged, measurements)
        })
    }

    pub(super) fn stage_activation(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        width: u64,
        fill: impl FnOnce(
            &mut Self,
            &mut StagedDeviceActivation<B::Allocation>,
        ) -> Result<(), RuntimeError>,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        let bytes = match width.checked_mul(4) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let id = match self.activation_store.reserve(bytes) {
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
        staged.push_allocation(allocation, bytes);
        match fill(self, &mut staged) {
            Ok(()) => Ok(Pending { id, staged }),
            Err(primary) => {
                Err(self.discard_attention(operation, execution, Pending { id, staged }, primary))
            }
        }
    }

    pub(super) fn build_latent_attention(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        keys: LatentKeys,
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<Pending<B::Allocation>, RuntimeError> {
        macro_rules! step {
            ($work:expr, $slot:expr) => {
                match self.latent_intermediate(
                    operation,
                    execution,
                    c,
                    $work,
                    slots,
                    $slot,
                    measurements,
                ) {
                    Ok(id) => id,
                    Err(e) => return Err(e),
                }
            };
        }
        macro_rules! retire {
            ($($slot:expr),+) => {
                $(match self.retire_attention(slots, $slot) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                })+
            };
        }
        // A quantized-input policy quantizes the input of a projection into the one
        // quantized slot, which retires right after the projection that reads it.
        let hidden = c.plan.hidden_size();
        let quantized = c.qat.is_some();
        let qa_input = if quantized {
            step!(LatentWork::Quantize(c.input, hidden), QUANTIZED_SLOT)
        } else {
            c.input
        };
        let qa = step!(LatentWork::QueryDown(qa_input), 0);
        retire!(QUANTIZED_SLOT);
        let qr = step!(LatentWork::QueryNorm(qa), 1);
        retire!(0);
        let q0_input = if quantized {
            step!(
                LatentWork::Quantize(qr, c.plan.query_rank()),
                QUANTIZED_SLOT
            )
        } else {
            qr
        };
        let q0 = step!(LatentWork::QueryUp(q0_input), 2);
        // An indexed layer's indexer query reads the same (quantized) query-norm row;
        // it is only needed while a compressed row is visible.
        if let (LatentKeys::Compressor(run), true) = (keys, c.indexer.is_some())
            && run.visible_rows() > 0
        {
            match self.build_indexer_query(operation, execution, c, q0_input, slots, measurements) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        retire!(QUANTIZED_SLOT, 1);
        let q1 = step!(LatentWork::HeadNorm(q0), 3);
        retire!(2);
        let q2 = step!(LatentWork::QueryRotary(q1), 4);
        retire!(3);
        let kva_input = if quantized {
            step!(LatentWork::Quantize(c.input, hidden), QUANTIZED_SLOT)
        } else {
            c.input
        };
        let kva = step!(LatentWork::KeyValueDown(kva_input), 5);
        retire!(QUANTIZED_SLOT);
        let kv0 = step!(LatentWork::KeyValueNorm(kva), 6);
        retire!(5);
        // Without a cache the rotated row is an activation (slot 7); with one it is
        // written straight into the pending cache row and attention reads the window.
        let o0 = match keys {
            LatentKeys::Own => {
                let kv1 = step!(LatentWork::KeyValueRotary(kv0), 7);
                retire!(6);
                step!(LatentWork::Attend(q2, kv1), 8)
            }
            LatentKeys::Compressor(run) => {
                let gathered = match self.build_compressor_keys(
                    operation,
                    execution,
                    c,
                    run,
                    slots,
                    measurements,
                ) {
                    Ok(v) => v,
                    Err(e) => return Err(e),
                };
                step!(
                    LatentWork::Compressed(CompressorWork::Attend(q2, gathered)),
                    8
                )
            }
            LatentKeys::Window(kv, first_row) => {
                match self.write_key_value_row(
                    operation,
                    c,
                    (kv, c.key_value_rotary, Side::Main),
                    kv0,
                    measurements,
                ) {
                    Ok(()) => {}
                    Err(e) => return Err(e),
                }
                retire!(6);
                step!(LatentWork::AttendWindow(q2, kv, first_row), 8)
            }
        };
        retire!(4, 7, GATHERED_SLOT);
        let o1 = step!(LatentWork::OutputRotary(o0), 9);
        retire!(8);
        let latent = step!(LatentWork::OutputDown(o1), 10);
        retire!(9);
        // The output projection quantizes the latent. Both the latent and its quantized
        // copy stay owned by their slots until the staged output is published.
        let up_input = if quantized {
            step!(
                LatentWork::Quantize(latent, c.plan.latent_width()),
                QUANTIZED_SLOT
            )
        } else {
            latent
        };
        self.stage_latent(
            operation,
            execution,
            c,
            LatentWork::OutputUp(up_input),
            measurements,
        )
    }
}
