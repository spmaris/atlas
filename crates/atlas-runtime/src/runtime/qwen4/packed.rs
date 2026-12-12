//! Routed experts of a 4-bit packed checkpoint: E2M1 codes, E4M3 block scales
//! and one F32 tensor scale per matrix, run through the block-scaled E2M1
//! linear operation.

use atlas_backend::{DeviceAllocationView, ModelBackend, PackedExpertViews, PackedMatrixViews};
use atlas_core::{StoredDType, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, Weight, keep, step, undo, undo_bk, view, view_mut};
use super::lifecycle::need;
use crate::DeviceStore;
use crate::RuntimeError;

/// Columns covered by one block-scale byte.
const BLOCK: u64 = 16;

/// The three stored members of one packed matrix.
pub(super) struct PackedWeight<'a, A: atlas_backend::DeviceAllocation> {
    pub(super) codes: Weight<'a, A>,
    scales: Weight<'a, A>,
    tensor_scale: Weight<'a, A>,
}

fn whole<'x, A: atlas_backend::DeviceAllocation>(
    w: &'x Weight<'_, A>,
) -> Result<DeviceAllocationView<'x, A>, atlas_backend::BackendError> {
    DeviceAllocationView::new(w.view.allocation(), w.view.offset(), w.view.length())
}

impl<A: atlas_backend::DeviceAllocation> PackedWeight<'_, A> {
    /// Whether the members are stored as E2M1 codes, E4M3 scales, F32 tensor scale.
    pub(super) fn stored_as_e2m1(&self) -> bool {
        self.codes.dtype == StoredDType::U8
            && self.scales.dtype == StoredDType::F8E4M3
            && self.tensor_scale.dtype == StoredDType::F32
    }

    pub(super) fn views(
        &self,
        site: Site,
        op: usize,
    ) -> Result<PackedMatrixViews<'_, A>, RuntimeError> {
        match (
            whole(&self.codes),
            whole(&self.scales),
            whole(&self.tensor_scale),
        ) {
            (Ok(codes), Ok(block_scales), Ok(tensor_scale)) => Ok(PackedMatrixViews {
                codes,
                block_scales,
                tensor_scale,
            }),
            (Err(e), ..) | (_, Err(e), _) | (.., Err(e)) => Err(site.err(op, e)),
        }
    }
}

impl<'a, B: ModelBackend> Kernels<'a, B> {
    /// The gate-up and down matrices of a packed expert, looking the group up once.
    pub(super) fn packed_expert(
        &self,
        group: WeightGroupId,
    ) -> Result<[PackedWeight<'a, B::Allocation>; 2], RuntimeError> {
        let store: &'a DeviceStore<B::Allocation> = self.store;
        let (Some(plan_group), Some(stored)) = (self.plan.weight_group(group), store.group(group))
        else {
            return Err(RuntimeError::UnknownWeightGroup { group });
        };
        let op = self.op;
        let weight = |role: TensorRole| -> Result<Weight<'a, B::Allocation>, RuntimeError> {
            let tensor = need(plan_group.members().find(|m| m.role() == role))?.tensor();
            let buffer = need(stored.tensor(tensor))?;
            let span = buffer.span();
            let owned = need(stored.allocations().get(span.allocation_index()))?;
            let view = DeviceAllocationView::new(owned.allocation(), span.offset(), span.length())
                .map_err(|e| Site::Linear.err(op, e))?;
            Ok(Weight {
                view,
                dtype: buffer.stored_dtype(),
                shape: buffer.shape(),
                scales: None,
            })
        };
        let matrix = |[codes, scales, tensor_scale]: [TensorRole; 3]| {
            Ok::<_, RuntimeError>(PackedWeight {
                codes: weight(codes)?,
                scales: weight(scales)?,
                tensor_scale: weight(tensor_scale)?,
            })
        };
        Ok([
            matrix([
                TensorRole::ExpertGateUpWeight,
                TensorRole::ExpertGateUpScale,
                TensorRole::ExpertGateUpTensorScale,
            ])?,
            matrix([
                TensorRole::ExpertDownWeight,
                TensorRole::ExpertDownScale,
                TensorRole::ExpertDownTensorScale,
            ])?,
        ])
    }

    /// Whether the weight group stores its expert matrices packed.
    pub(super) fn is_packed_expert(&self, group: WeightGroupId) -> bool {
        match self.plan.weight_group(group) {
            Some(plan_group) => plan_group
                .members()
                .any(|m| m.role() == TensorRole::ExpertGateUpTensorScale),
            None => false,
        }
    }

    pub(super) fn packed_weight(
        &self,
        group: WeightGroupId,
        codes: TensorRole,
        scales: TensorRole,
        tensor_scale: TensorRole,
    ) -> Result<PackedWeight<'a, B::Allocation>, RuntimeError> {
        Ok(PackedWeight {
            codes: step!(self.weight(group, codes)),
            scales: step!(self.weight(group, scales)),
            tensor_scale: step!(self.weight(group, tensor_scale)),
        })
    }

    /// `rows` output rows starting at `row0` of a packed `[_, cols]` matrix
    /// times the F32 vector `x`.
    pub(super) fn lin_e2m1(
        &mut self,
        x: &B::Allocation,
        w: &PackedWeight<'_, B::Allocation>,
        row0: u64,
        rows: u64,
        cols: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        if !w.stored_as_e2m1() || !cols.is_multiple_of(BLOCK) {
            return Err(RuntimeError::ForwardContract);
        }
        let mut out = step!(self.take(Site::Linear, rows * 4));
        let mut held = Vec::new();
        let iv = undo!(self, held + out, view(Site::Linear, self.op, x));
        let cv = undo_bk!(
            self,
            held + out,
            Site::Linear,
            DeviceAllocationView::new(
                w.codes.view.allocation(),
                w.codes.view.offset() + row0 * cols / 2,
                rows * cols / 2
            )
        );
        let sv = undo_bk!(
            self,
            held + out,
            Site::Linear,
            DeviceAllocationView::new(
                w.scales.view.allocation(),
                w.scales.view.offset() + row0 * cols / BLOCK,
                rows * cols / BLOCK
            )
        );
        let tv = undo_bk!(
            self,
            held + out,
            Site::Linear,
            DeviceAllocationView::new(
                w.tensor_scale.view.allocation(),
                w.tensor_scale.view.offset(),
                4
            )
        );
        let ov = undo!(self, held + out, view_mut(Site::Linear, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Linear,
            self.memory.execute_block_scaled_e2m1_linear(
                iv,
                cv,
                sv,
                tv,
                cols,
                rows,
                self.precision,
                ov
            )
        );
        Ok(out)
    }

    /// Gate, up and activation of a packed expert, then its down projection.
    /// Returns the held temporaries `[gate, up, activation, contribution]`.
    pub(super) fn packed_expert_product(
        &mut self,
        group: WeightGroupId,
        x: &B::Allocation,
    ) -> Result<(Vec<B::Allocation>, u64), RuntimeError> {
        let gate_up = step!(self.packed_weight(
            group,
            TensorRole::ExpertGateUpWeight,
            TensorRole::ExpertGateUpScale,
            TensorRole::ExpertGateUpTensorScale,
        ));
        let (rows, hidden) = match gate_up.codes.shape {
            [rows, half] if rows % 2 == 0 => (*rows, *half * 2),
            _ => return Err(RuntimeError::ForwardContract),
        };
        let inter = rows / 2;
        let mut held = vec![step!(self.lin_e2m1(x, &gate_up, 0, inter, hidden))];
        keep!(self, held, self.lin_e2m1(x, &gate_up, inter, inter, hidden));
        keep!(self, held, self.glu(&held[0], &held[1], inter));
        let down = undo!(
            self,
            held,
            self.packed_weight(
                group,
                TensorRole::ExpertDownWeight,
                TensorRole::ExpertDownScale,
                TensorRole::ExpertDownTensorScale,
            )
        );
        keep!(self, held, self.lin_e2m1(&held[2], &down, 0, hidden, inter));
        Ok((held, hidden))
    }

    /// Every chosen packed expert of one token (ascending id order, with its
    /// router weight) in one fused backend call; the result is the routed sum.
    pub(super) fn packed_experts(
        &mut self,
        chosen: &[(WeightGroupId, f32)],
        x: &B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let mut gate_ups = Vec::with_capacity(chosen.len());
        let mut downs = Vec::with_capacity(chosen.len());
        for (group, _) in chosen {
            gate_ups.push(step!(self.packed_weight(
                *group,
                TensorRole::ExpertGateUpWeight,
                TensorRole::ExpertGateUpScale,
                TensorRole::ExpertGateUpTensorScale,
            )));
            downs.push(step!(self.packed_weight(
                *group,
                TensorRole::ExpertDownWeight,
                TensorRole::ExpertDownScale,
                TensorRole::ExpertDownTensorScale,
            )));
        }
        let (rows, hidden) = match gate_ups.first().map(|w| w.codes.shape) {
            Some([rows, half]) if rows % 2 == 0 => (*rows, *half * 2),
            _ => return Err(RuntimeError::ForwardContract),
        };
        if !gate_ups
            .iter()
            .chain(&downs)
            .all(PackedWeight::stored_as_e2m1)
        {
            return Err(RuntimeError::ForwardContract);
        }
        let inter = rows / 2;
        let mut experts = Vec::with_capacity(chosen.len());
        for (gate_up, down) in gate_ups.iter().zip(&downs) {
            experts.push(PackedExpertViews {
                gate_up: step!(gate_up.views(Site::Expert, self.op)),
                down: step!(down.views(Site::Expert, self.op)),
            });
        }
        let weights: Vec<f32> = chosen.iter().map(|(_, w)| *w).collect();
        let mut held = Vec::new();
        let mut activation = step!(self.take(Site::Expert, chosen.len() as u64 * inter * 4));
        let mut out = undo!(self, held + activation, self.take(Site::Expert, hidden * 4));
        let iv = undo!(
            self,
            held + activation + out,
            view(Site::Expert, self.op, x)
        );
        let av = undo!(
            self,
            held + activation + out,
            view_mut(Site::Expert, self.op, &mut activation)
        );
        let ov = undo!(
            self,
            held + activation + out,
            view_mut(Site::Expert, self.op, &mut out)
        );
        undo_bk!(
            self,
            held + activation + out,
            Site::Expert,
            self.memory.execute_packed_routed_experts(
                iv,
                &experts,
                &weights,
                hidden,
                inter,
                self.precision,
                av,
                ov
            )
        );
        self.put(activation);
        Ok(out)
    }
}
