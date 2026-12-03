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
    pub(super) fn build_group_rows(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        c: &CheckedLatentAttention,
        (run, first): (CompressorRun, u64),
        slots: &mut [Option<ActivationId>; SLOTS],
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let main = match run.compressed {
            Some(v) => (Side::Main, run.pre_pool, v),
            None => return Err(contract(operation)),
        };
        let mut sides = vec![main];
        if let (Some(indexer), true) = (run.indexer, c.indexer.is_some()) {
            match indexer.compressed {
                Some(v) => sides.push((Side::Indexer, indexer.pre_pool, v)),
                None => return Err(contract(operation)),
            }
        }
        for (side, pre_pool, compressed) in sides {
            let rotary = match c.side(side) {
                Some(v) => v.rotary,
                None => return Err(contract(operation)),
            };
            let pooled = match self.latent_intermediate(
                operation,
                execution,
                c,
                LatentWork::Compressed(CompressorWork::Pool(side, pre_pool, first)),
                slots,
                POOLED_SLOT,
                measurements,
            ) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let normalized = match self.latent_intermediate(
                operation,
                execution,
                c,
                LatentWork::Compressed(CompressorWork::Norm(side, pooled)),
                slots,
                POOLED_NORM_SLOT,
                measurements,
            ) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            match self.retire_attention(slots, POOLED_SLOT) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            match self.write_key_value_row(
                operation,
                c,
                (compressed, rotary, side),
                normalized,
                measurements,
            ) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
            match self.retire_attention(slots, POOLED_NORM_SLOT) {
                Ok(()) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// The oracle's tail of an indexer compressed row after its rotation: the
    /// BF16 rounding of the rotated row, then the Hadamard rotation and, under
    /// QAT, the FP4 fake quantization, in place in the pending cache row.
    pub(super) fn finish_indexer_row(
        backend_memory: &mut B,
        operation: usize,
        c: &CheckedLatentAttention,
        (output, offset): (&mut B::Allocation, u64),
        measurements: &mut crate::observability::ExecutionMeasurements,
    ) -> Result<(), RuntimeError> {
        let indexer = match &c.indexer {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        if c.qat.is_some_and(|qat| qat.bf16) {
            let mut timing = Timing {
                execution: &mut measurements.execution_nanoseconds,
                synchronization: &mut measurements.synchronization_nanoseconds,
                saturated: &mut measurements.measurement_saturated,
                defer: measurements.defer,
            };
            match round_bf16_in_place(
                backend_memory,
                output,
                offset,
                indexer.compressor.row,
                &mut timing,
            ) {
                Ok(()) => {}
                Err(failure) => {
                    let (phase, source) = failure.into_parts();
                    return Err(backend(operation, phase, source));
                }
            }
        }
        let rows = match DeviceAllocationViewMut::new(output, offset, indexer.hadamard.bytes()) {
            Ok(v) => v,
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        };
        let started = Instant::now();
        let executed = backend_memory.execute_hadamard_fp4(rows, indexer.hadamard);
        add_execution(measurements, started);
        match executed {
            Ok(()) => {}
            Err(e) => return Err(backend(operation, NumericalExecutionOperation::Execute, e)),
        }
        let started = Instant::now();
        let synchronized = wait_unless_deferred(measurements.defer, || {
            backend_memory.synchronize_hadamard_fp4()
        });
        crate::observability::add_time(
            &mut measurements.synchronization_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measurements.measurement_saturated,
        );
        match synchronized {
            Ok(()) => Ok(()),
            Err(e) => Err(backend(
                operation,
                NumericalExecutionOperation::Synchronize,
                e,
            )),
        }
    }
}
