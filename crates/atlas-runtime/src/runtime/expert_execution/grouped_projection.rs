//! The products of grouped expert rows and one matrix, in the kernel the
//! matrix's storage asks for.

use super::expert_work::{ProjectionInput, launch_projection};
use super::*;
use atlas_backend::{
    ActivationScaleRows, PackedF4Geometry, PackedF4RowInput, PackedF4RowsGeometry,
};
use atlas_core::{ModelPlan, TensorSpec};

/// Rows chosen from a block of `total` rows of `columns` values. Under a
/// quantized-input policy the scales of all rows follow the values.
#[derive(Clone, Copy)]
pub(super) struct BlockRows<'a> {
    pub(super) block: ActivationId,
    pub(super) total: u64,
    pub(super) columns: u64,
    pub(super) rows: &'a [u32],
}

/// What a launch may use besides its output.
pub(super) struct Parts<'a, B: ModelBackend> {
    pub(super) memory: &'a mut B,
    pub(super) activations: &'a DeviceActivationStore<B::Allocation>,
    pub(super) weights: &'a DeviceStore<B::Allocation>,
    pub(super) plan: &'a ModelPlan,
    pub(super) device: DeviceId,
    pub(super) op: usize,
}

/// A launch's own result inside the checks that come before it.
pub(super) type Launched = Result<Result<(), BackendError>, RuntimeError>;

impl<'a, B: ModelBackend> Parts<'a, B> {
    /// `values` F32 values of activation `id` from value `first` on.
    pub(super) fn read(
        &self,
        id: ActivationId,
        first: u64,
        values: u64,
    ) -> Result<DeviceAllocationView<'a, B::Allocation>, RuntimeError> {
        let op = self.op;
        let activation = match self.activations.activation(id) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let span = activation.span();
        let start = first.checked_mul(4);
        let bytes = values.checked_mul(4);
        let (start, bytes) = match (start, bytes) {
            (Some(start), Some(bytes))
                if start
                    .checked_add(bytes)
                    .is_some_and(|end| end <= span.length()) =>
            {
                (start, bytes)
            }
            _ => return Err(contract(op)),
        };
        if activation.logical_dtype() != StoredDType::F32 || activation.device_id() != self.device {
            return Err(contract(op));
        }
        let owned = match activation.allocations().get(span.allocation_index()) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        match DeviceAllocationView::new(owned.allocation(), span.offset() + start, bytes) {
            Ok(view) => Ok(view),
            Err(source) => Err(backend(op, Phase::Execute, source)),
        }
    }

    /// The values and scales of `rows` consecutive rows from `first` on.
    fn read_rows(
        &self,
        source: BlockRows<'_>,
        block: Option<u64>,
        (first, rows): (u64, u64),
    ) -> Result<ProjectionInput<'a, B::Allocation>, RuntimeError> {
        let columns = source.columns;
        let values = match self.read(source.block, first * columns, rows * columns) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let activation = match block {
            None => None,
            Some(block) if block > 0 && columns.is_multiple_of(block) => {
                let each = columns / block;
                let start = source.total * columns + first * each;
                match self.read(source.block, start, rows * each) {
                    Ok(scales) => Some((scales, block)),
                    Err(error) => return Err(error),
                }
            }
            Some(_) => return Err(contract(self.op)),
        };
        Ok(ProjectionInput { values, activation })
    }

    fn projection(&self, group: WeightGroupId, role: TensorRole) -> Option<&'a TensorSpec> {
        let group = self.plan.weight_group(group);
        let member = group.and_then(|group| group.members().find(|one| one.role() == role));
        member.and_then(|member| self.plan.tensor(member.tensor()))
    }

    /// The product of the rows and one expert matrix: one launch for packed
    /// 4-bit storage, one launch per row for any other.
    pub(super) fn project(
        &mut self,
        (group, role): (WeightGroupId, TensorRole),
        block: Option<u64>,
        source: BlockRows<'_>,
        rows: u64,
        mut output: DeviceAllocationViewMut<'_, B::Allocation>,
    ) -> Launched {
        let op = self.op;
        let columns = source.columns;
        let spec = match self.projection(group, role) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        if spec.packed_layout().is_some() {
            return self.project_packed((group, spec), block, source, rows, output);
        }
        let bytes = rows * 4;
        let mut offset = output.offset();
        for row in source.rows {
            let input = match self.read_rows(source, block, (u64::from(*row), 1)) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let target = match DeviceAllocationViewMut::new(output.allocation_mut(), offset, bytes)
            {
                Ok(value) => value,
                Err(source) => return Ok(Err(source)),
            };
            offset += bytes;
            match launch_projection(
                self.memory,
                self.weights,
                (op, group),
                spec,
                input,
                [columns, rows],
                target,
            ) {
                Ok(Ok(())) => {}
                failed => return failed,
            }
        }
        Ok(Ok(()))
    }

    fn project_packed(
        &mut self,
        (group, spec): (WeightGroupId, &TensorSpec),
        block: Option<u64>,
        source: BlockRows<'_>,
        rows: u64,
        output: DeviceAllocationViewMut<'_, B::Allocation>,
    ) -> Launched {
        let op = self.op;
        let ProjectionInput { values, activation } =
            match self.read_rows(source, block, (0, source.total)) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        let weights = match weight(self.weights, group, spec.id(), op) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let scale = match spec.quantization().and_then(|one| one.scale()) {
            Some(value) => value,
            None => return Err(contract(op)),
        };
        let scales = match weight(self.weights, group, scale, op) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let geometry = match PackedF4Geometry::new(source.columns, rows)
            .and_then(|product| PackedF4RowsGeometry::new(product, source.total))
        {
            Ok(value) => value,
            Err(source) => return Ok(Err(source)),
        };
        let input = PackedF4RowInput {
            values,
            activation: activation.map(|(scales, block)| ActivationScaleRows { scales, block }),
            rows: source.rows,
        };
        Ok(self
            .memory
            .execute_packed_f4_rows_to_f32(input, weights, scales, geometry, output))
    }
}
