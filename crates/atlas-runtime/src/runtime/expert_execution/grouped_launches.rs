//! The launches of grouped expert rows. Each writes the front of an activation
//! that is already in the store, reads others, and is waited for unless the
//! expert window defers the wait.

use super::grouped_buffers::{GroupShape, SliceBuffers};
use super::grouped_projection::{BlockRows, Launched, Parts};
use super::*;
use atlas_backend::{RowAccumulationGeometry, RowContribution};

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// Launches into the first `values` values of `target`, waits unless the
    /// window defers it, and rounds the result to BF16 if asked.
    fn launch_block(
        &mut self,
        op: usize,
        (target, values): (ActivationId, u64),
        round: bool,
        m: &mut ExpertMeasurements,
        launch: impl FnOnce(Parts<'_, B>, DeviceAllocationViewMut<'_, B::Allocation>) -> Launched,
    ) -> Result<(), RuntimeError> {
        let bytes = match values.checked_mul(4) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let defer = self.defers_expert_wait(op);
        let device = self.device_memory.device().id();
        let memory = &mut self.device_memory;
        let weights = &self.weights.device_store;
        let plan = &self.plan;
        let written =
            self.activation_store
                .write_in_place(target, |activations, allocation, span| {
                    if bytes > span.length() {
                        return Err(contract(op));
                    }
                    let output = match DeviceAllocationViewMut::new(
                        &mut *allocation,
                        span.offset(),
                        bytes,
                    ) {
                        Ok(value) => value,
                        Err(source) => return Err(backend(op, Phase::Execute, source)),
                    };
                    let parts = Parts {
                        memory: &mut *memory,
                        activations,
                        weights,
                        plan,
                        device,
                        op,
                    };
                    let started = Instant::now();
                    let launched = launch(parts, output);
                    let mut timing = Timing {
                        execution: &mut m.execution_nanoseconds,
                        synchronization: &mut m.synchronization_nanoseconds,
                        saturated: &mut m.measurement_saturated,
                        defer,
                    };
                    timing.execute(started);
                    match launched {
                        Ok(Ok(())) => {}
                        Ok(Err(source)) => return Err(backend(op, Phase::Execute, source)),
                        Err(error) => return Err(error),
                    }
                    if !defer {
                        let started = Instant::now();
                        let waited = memory.wait();
                        timing.synchronize(started);
                        match waited {
                            Ok(()) => {}
                            Err(source) => return Err(backend(op, Phase::Synchronize, source)),
                        }
                    }
                    if !round {
                        return Ok(());
                    }
                    match round_bf16_in_place(
                        memory,
                        allocation,
                        span.offset(),
                        values,
                        &mut timing,
                    ) {
                        Ok(()) => Ok(()),
                        Err(failure) => {
                            let (phase, source) = failure.into_parts();
                            Err(backend(op, phase, source))
                        }
                    }
                });
        match written {
            Ok(result) => result,
            Err(source) => Err(RuntimeError::ActivationStore {
                activation: target,
                source,
            }),
        }
    }

    /// Copies the row `input` to row `index` of the block `target` of `rows`
    /// rows, bit for bit.
    pub(super) fn copy_row(
        &mut self,
        op: usize,
        shape: GroupShape,
        input: ActivationId,
        (index, rows): (usize, usize),
        target: ActivationId,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let geometry = match RowAccumulationGeometry::new(shape.hidden, rows as u64) {
            Ok(value) => value,
            Err(source) => return Err(backend(op, Phase::Execute, source)),
        };
        let row = match u32::try_from(index) {
            Ok(value) => value,
            Err(_) => return Err(contract(op)),
        };
        let values = geometry.sum_bytes() / 4;
        self.launch_block(op, (target, values), false, m, |parts, output| {
            let input = match parts.read(input, 0, shape.hidden) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let copy = [RowContribution::First { row }];
            Ok(parts
                .memory
                .execute_row_accumulation(input, &copy, geometry, output))
        })
    }

    /// Quantizes the first `values` values of `source`: all values, then all
    /// scales.
    pub(super) fn quantize_block(
        &mut self,
        op: usize,
        shape: GroupShape,
        source: ActivationId,
        values: u64,
        target: ActivationId,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let block = match shape.block {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let geometry = match atlas_backend::ActivationQuantizationGeometry::new(values, block) {
            Ok(value) => value,
            Err(source) => return Err(backend(op, Phase::Execute, source)),
        };
        let width = values + geometry.blocks();
        self.launch_block(op, (target, width), false, m, |parts, output| {
            match parts.read(source, 0, values) {
                Ok(input) => Ok(parts
                    .memory
                    .execute_activation_quantization(input, geometry, output)),
                Err(error) => Err(error),
            }
        })
    }

    /// Projects the chosen rows into the front of the target, rounded.
    pub(super) fn project_rows(
        &mut self,
        (op, group): (usize, WeightGroupId),
        shape: GroupShape,
        source: BlockRows<'_>,
        (role, rows, target): (TensorRole, u64, ActivationId),
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let values = source.rows.len() as u64 * rows;
        self.launch_block(
            op,
            (target, values),
            shape.rounds,
            m,
            |mut parts, output| parts.project((group, role), shape.block, source, rows, output),
        )
    }

    /// The gated product of the piece, with one routing weight per row when the
    /// plan weights before the down projection.
    pub(super) fn gated_rows(
        &mut self,
        op: usize,
        buffers: &SliceBuffers,
        rows: usize,
        weights: Option<&[f32]>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let shape = buffers.shape;
        let n = shape.intermediate;
        let values = rows as u64 * n;
        let target = (buffers.product, values);
        self.launch_block(op, target, shape.rounds, m, |parts, output| {
            let gate = match parts.read(buffers.gate, 0, values) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let up = match parts.read(buffers.up, 0, values) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            Ok(match weights {
                Some(weights) => parts.memory.execute_gated_product_rows(
                    gate,
                    up,
                    n,
                    shape.limit,
                    weights,
                    output,
                ),
                None => {
                    parts
                        .memory
                        .execute_gated_product(gate, up, values, shape.limit, None, output)
                }
            })
        })
    }

    /// Quantizes the products of the piece if the plan does, and returns the
    /// block the down projection reads.
    pub(super) fn quantize_product(
        &mut self,
        op: usize,
        buffers: &SliceBuffers,
        rows: usize,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let target = match buffers.quantized_product {
            Some(value) => value,
            None => return Ok(buffers.product),
        };
        let values = rows as u64 * buffers.shape.intermediate;
        match self.quantize_block(op, buffers.shape, buffers.product, values, target, m) {
            Ok(()) => Ok(target),
            Err(error) => Err(error),
        }
    }

    /// Multiplies each down-projected row by its routing weight.
    pub(super) fn weigh_rows(
        &mut self,
        op: usize,
        buffers: &SliceBuffers,
        weights: &[f32],
        target: ActivationId,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let h = buffers.shape.hidden;
        let values = weights.len() as u64 * h;
        self.launch_block(op, (target, values), false, m, |parts, mut output| {
            let mut offset = output.offset();
            for (row, scale) in (0_u64..).zip(weights) {
                let input = match parts.read(buffers.down, row * h, h) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let target =
                    match DeviceAllocationViewMut::new(output.allocation_mut(), offset, h * 4) {
                        Ok(value) => value,
                        Err(source) => return Ok(Err(source)),
                    };
                offset += h * 4;
                match parts.memory.execute_scale(input, h, *scale, target) {
                    Ok(()) => {}
                    Err(source) => return Ok(Err(source)),
                }
            }
            Ok(Ok(()))
        })
    }

    /// Adds the piece's contributions to the sums of their rows. The first
    /// contribution of a row is copied, not added to zero.
    pub(super) fn add_to_sums(
        &mut self,
        op: usize,
        buffers: &SliceBuffers,
        contributions: ActivationId,
        rows: &[u32],
        begun: &mut [bool],
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let h = buffers.shape.hidden;
        let mut terms = Vec::with_capacity(rows.len());
        for &row in rows {
            match begun.get_mut(row as usize) {
                Some(begun) if *begun => terms.push(RowContribution::Next { row }),
                Some(begun) => {
                    *begun = true;
                    terms.push(RowContribution::First { row });
                }
                None => return Err(contract(op)),
            }
        }
        let geometry = match RowAccumulationGeometry::new(h, buffers.rows) {
            Ok(value) => value,
            Err(source) => return Err(backend(op, Phase::Execute, source)),
        };
        let target = (buffers.sums, geometry.sum_bytes() / 4);
        self.launch_block(op, target, false, m, |parts, output| {
            match parts.read(contributions, 0, rows.len() as u64 * h) {
                Ok(input) => Ok(parts
                    .memory
                    .execute_row_accumulation(input, &terms, geometry, output)),
                Err(error) => Err(error),
            }
        })
    }

    /// Copies one finished sum into an activation of its own, rounded.
    pub(super) fn finish_row(
        &mut self,
        at: (usize, ExecutionContext),
        buffers: &SliceBuffers,
        row: usize,
        outputs: &mut Vec<ActivationId>,
        m: &mut ExpertMeasurements,
    ) -> Result<(), RuntimeError> {
        let h = buffers.shape.hidden;
        let output = match self.allocate_values(at, Some(h), outputs, m) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let first = row as u64 * h;
        let round = buffers.shape.rounds;
        self.launch_block(at.0, (output, h), round, m, |parts, output| {
            match parts.read(buffers.sums, first, h) {
                Ok(input) => Ok(parts.memory.execute_scale(input, h, 1., output)),
                Err(error) => Err(error),
            }
        })
    }
}
