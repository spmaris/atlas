//! The activations of one slice of grouped rows: how much room they take, and
//! their allocation and release.
//!
//! The scratch of a piece is allocated once per slice and overwritten by the
//! next piece. That needs no wait: all launches run on one stream, in order.

use super::*;
use crate::runtime::quantization_execution::QatMode;
use atlas_backend::MAX_EXPERT_ROWS;

/// Widths and policy of the grouped launches of one operation.
#[derive(Clone, Copy, Debug)]
pub(super) struct GroupShape {
    pub(super) hidden: u64,
    pub(super) intermediate: u64,
    pub(super) limit: f32,
    /// Values per activation scale, under a quantized-input policy.
    pub(super) block: Option<u64>,
    /// Whether projections, products and sums are rounded to BF16.
    pub(super) rounds: bool,
    pub(super) weight_after_down: bool,
}

/// The committed activations of one slice.
pub(super) struct SliceBuffers {
    pub(super) shape: GroupShape,
    /// Rows of the slice.
    pub(super) rows: u64,
    /// `[rows, hidden]`, quantized under a quantized-input policy: all values,
    /// then all scales.
    pub(super) input: ActivationId,
    pub(super) sums: ActivationId,
    pub(super) gate: ActivationId,
    pub(super) up: ActivationId,
    pub(super) product: ActivationId,
    pub(super) quantized_product: Option<ActivationId>,
    pub(super) down: ActivationId,
    /// The weighted down projection of plans that weight after it.
    pub(super) weighted: Option<ActivationId>,
}

fn with_scales(values: u64, block: Option<u64>) -> Option<u64> {
    match block {
        None => Some(0),
        Some(0) => None,
        Some(block) if values.is_multiple_of(block) => values.checked_add(values / block),
        Some(_) => None,
    }
}

impl GroupShape {
    /// `None` for plans whose experts have no grouped form, or whose sizes
    /// overflow.
    pub(super) fn new(plan: ExpertPlan, qat: Option<QatMode>) -> Option<Self> {
        let weight_after_down = plan.weight_placement() == RoutingWeightPlacement::AfterDown;
        if plan.has_fused_gate_up()
            || plan.has_gated_shared_expert()
            || (qat.is_some() && weight_after_down)
        {
            return None;
        }
        Some(Self {
            hidden: plan.hidden_size(),
            intermediate: plan.intermediate_size(),
            limit: plan.clamp_limit(),
            block: qat.map(|mode| mode.activation_block),
            rounds: qat.is_some_and(|mode| mode.bf16),
            weight_after_down,
        })
    }

    /// Bytes per row of the slice, and per row of a piece. The gathered input,
    /// its quantized copy, the sum and the output are all counted, as retired
    /// activations keep their room until the barrier.
    fn row_bytes(self) -> Option<(u64, u64)> {
        let slice = self
            .hidden
            .checked_mul(3)?
            .checked_add(with_scales(self.hidden, self.block)?)?;
        let weighted = if self.weight_after_down {
            self.hidden
        } else {
            0
        };
        let piece = self
            .intermediate
            .checked_mul(3)?
            .checked_add(with_scales(self.intermediate, self.block)?)?
            .checked_add(self.hidden)?
            .checked_add(weighted)?;
        Some((slice.checked_mul(4)?, piece.checked_mul(4)?))
    }

    /// The most rows per slice for `rows` rows that together stay within `free`
    /// bytes. The outputs of finished slices stay while later slices run, so
    /// the outputs of all `rows` are set aside first.
    pub(super) fn rows_within(self, free: u64, rows: usize) -> usize {
        let (slice, piece) = match self.row_bytes() {
            Some(value) => value,
            None => return 0,
        };
        let output = self.hidden.saturating_mul(4);
        let all = u64::try_from(rows).unwrap_or(u64::MAX);
        let free = match free.checked_sub(output.saturating_mul(all)) {
            Some(value) => value,
            None => return 0,
        };
        // `slice` counts the row's own output, which is set aside already.
        let slice = slice.saturating_sub(output);
        let full = MAX_EXPERT_ROWS as u64;
        // From a full piece on, only the bytes per row of the slice grow.
        let beyond = piece
            .checked_mul(full)
            .and_then(|scratch| free.checked_sub(scratch))
            .map_or(0, |left| left / slice);
        let fitting = if beyond >= full {
            beyond
        } else {
            slice.checked_add(piece).map_or(0, |both| free / both)
        };
        usize::try_from(fitting).unwrap_or(usize::MAX).min(rows)
    }
}

impl<B> Runtime<B>
where
    B: ModelBackend,
{
    /// One activation of `values` F32 values, owned by `owned` from here on.
    /// Its contents are undefined until a launch writes them.
    pub(super) fn allocate_values(
        &mut self,
        (op, execution): (usize, ExecutionContext),
        values: Option<u64>,
        owned: &mut Vec<ActivationId>,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, RuntimeError> {
        let values = match values {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let bytes = match values.checked_mul(4) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let id = match self.reserve_activation(op, bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let allocation = match self.device_memory.allocate_device_bytes(bytes) {
            Ok(value) => value,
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
            vec![1, values],
            bytes,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, bytes),
        );
        staged.push_allocation(allocation, bytes);
        crate::observability::add(&mut m.allocated_outputs, 1, &mut m.measurement_saturated);
        match self.publish_expert(op, execution, Pending { id, staged }) {
            Ok(id) => {
                owned.push(id);
                Ok(id)
            }
            Err(error) => Err(error),
        }
    }

    /// The sums of the slice and the scratch of its largest piece.
    pub(super) fn allocate_slice(
        &mut self,
        at: (usize, ExecutionContext),
        shape: GroupShape,
        input: ActivationId,
        rows: usize,
        owned: &mut Vec<ActivationId>,
        m: &mut ExpertMeasurements,
    ) -> Result<SliceBuffers, RuntimeError> {
        let piece = rows.min(MAX_EXPERT_ROWS) as u64;
        let rows = rows as u64;
        let (h, n) = (shape.hidden, shape.intermediate);
        macro_rules! allocate {
            ($values:expr) => {
                match self.allocate_values(at, $values, owned, m) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                }
            };
        }
        let sums = allocate!(rows.checked_mul(h));
        let gate = allocate!(piece.checked_mul(n));
        let up = allocate!(piece.checked_mul(n));
        let product = allocate!(piece.checked_mul(n));
        let quantized_product = match shape.block {
            Some(_) => Some(allocate!(
                piece
                    .checked_mul(n)
                    .and_then(|values| with_scales(values, shape.block))
            )),
            None => None,
        };
        let down = allocate!(piece.checked_mul(h));
        let weighted = if shape.weight_after_down {
            Some(allocate!(piece.checked_mul(h)))
        } else {
            None
        };
        Ok(SliceBuffers {
            shape,
            rows,
            input,
            sums,
            gate,
            up,
            product,
            quantized_product,
            down,
            weighted,
        })
    }

    /// Copies the input rows into one block and quantizes it once, if the plan
    /// quantizes. Returns the block the projections read.
    pub(super) fn gather_inputs(
        &mut self,
        at: (usize, ExecutionContext),
        shape: GroupShape,
        inputs: &[ActivationId],
        owned: &mut Vec<ActivationId>,
        m: &mut ExpertMeasurements,
    ) -> Result<ActivationId, (usize, RuntimeError)> {
        let values = (inputs.len() as u64).checked_mul(shape.hidden);
        let gathered = match self.allocate_values(at, values, owned, m) {
            Ok(value) => value,
            Err(error) => return Err((0, error)),
        };
        for (index, input) in inputs.iter().enumerate() {
            match self.copy_row(at.0, shape, *input, (index, inputs.len()), gathered, m) {
                Ok(()) => {}
                Err(error) => return Err((index, error)),
            }
        }
        if shape.block.is_none() {
            return Ok(gathered);
        }
        let width = values.and_then(|values| with_scales(values, shape.block));
        let quantized = match self.allocate_values(at, width, owned, m) {
            Ok(value) => value,
            Err(error) => return Err((0, error)),
        };
        match self.quantize_block(at.0, shape, gathered, values.unwrap_or(0), quantized, m) {
            Ok(()) => {}
            Err(error) => return Err((0, error)),
        }
        owned.retain(|id| *id != gathered);
        match self.evict_activation(gathered) {
            Ok(_) => Ok(quantized),
            Err(error) => Err((0, error)),
        }
    }

    /// Releases `owned`; the first error wins and later ones are attached.
    pub(super) fn drain_group(
        &mut self,
        owned: &mut Vec<ActivationId>,
        mut primary: Option<RuntimeError>,
    ) -> Option<RuntimeError> {
        for id in owned.drain(..) {
            if let Err(secondary) = self.evict_activation(id) {
                primary = Some(match primary {
                    Some(primary) => RuntimeError::ExpertCleanup {
                        primary: Box::new(primary),
                        secondary: Box::new(secondary),
                    },
                    None => secondary,
                });
            }
        }
        primary
    }

    /// The same behind an error that has already happened.
    pub(super) fn drain_group_after(
        &mut self,
        owned: &mut Vec<ActivationId>,
        mut primary: RuntimeError,
    ) -> RuntimeError {
        for id in owned.drain(..) {
            if let Err(secondary) = self.evict_activation(id) {
                primary = RuntimeError::ExpertCleanup {
                    primary: Box::new(primary),
                    secondary: Box::new(secondary),
                };
            }
        }
        primary
    }
}
