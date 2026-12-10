use atlas_core::{
    LogicalElementKind, PackedElementOrder, PackedTensorLayout, QuantizationMetadata, StoredDType,
    TensorId, TensorRole, WeightGroupKind, WeightGroupMember,
};

use super::Declaration;
use crate::Qwen4Config;

/// Input columns covered by one E4M3 scale.
const BLOCK: u64 = 16;

impl Declaration {
    /// The `qwen4-q4/v1` pack: per layer, fused packed `gate_up_proj` and
    /// `down_proj` with their scales and per-expert tensor scales. The BF16
    /// expert tensors are never declared.
    pub(super) fn declare_packed_experts(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
        layer: u32,
    ) {
        let hidden = u64::from(config.hidden_size());
        let experts = u64::from(config.experts());
        let intermediate = u64::from(config.moe_intermediate_size());
        let gate_up = self.packed_matrix(
            format!("{prefix}mlp.experts.gate_up_proj"),
            [experts, 2 * intermediate, hidden],
            [
                TensorRole::ExpertGateUpWeight,
                TensorRole::ExpertGateUpScale,
                TensorRole::ExpertGateUpTensorScale,
            ],
        );
        let down = self.packed_matrix(
            format!("{prefix}mlp.experts.down_proj"),
            [experts, hidden, intermediate],
            [
                TensorRole::ExpertDownWeight,
                TensorRole::ExpertDownScale,
                TensorRole::ExpertDownTensorScale,
            ],
        );
        for expert in 0..config.experts() {
            let index = u64::from(expert);
            let members = gate_up
                .iter()
                .chain(down.iter())
                .map(|member| WeightGroupMember::slice(member.tensor(), member.role(), index))
                .collect();
            self.group(WeightGroupKind::Expert { layer, expert }, members);
        }
    }

    /// Declares `{name}.qweight`, `.scales` and `.tensor_scale` for one fused
    /// matrix of logical shape `[experts, rows, columns]`.
    fn packed_matrix(
        &mut self,
        name: String,
        [experts, rows, columns]: [u64; 3],
        [weight_role, scale_role, tensor_scale_role]: [TensorRole; 3],
    ) -> [WeightGroupMember; 3] {
        let scale_name = format!("{name}.scales");
        let quantization = QuantizationMetadata::new_block(
            [1, BLOCK as u32],
            Some(TensorId::from_name(&scale_name)),
        );
        let layout = PackedTensorLayout::new(
            LogicalElementKind::Float4E2M1,
            vec![experts, rows, columns],
            2,
            2,
            PackedElementOrder::LowThenHigh,
        );
        let weight = self.declare(
            format!("{name}.qweight"),
            &[experts, rows, columns / 2],
            StoredDType::U8,
            weight_role,
            Some(quantization),
            Some(layout),
        );
        let scale = self.declare(
            scale_name,
            &[experts, rows, columns / BLOCK],
            StoredDType::F8E4M3,
            scale_role,
            None,
            None,
        );
        let tensor_scale = self.declare(
            format!("{name}.tensor_scale"),
            &[experts],
            StoredDType::F32,
            tensor_scale_role,
            None,
            None,
        );
        [weight, scale, tensor_scale]
    }
}
