use std::collections::BTreeMap;

use atlas_core::{
    HyperConnectionSite, PackedTensorLayout, QuantizationMetadata, StoredDType, TensorId,
    TensorRole, TensorSpec, WeightGroup, WeightGroupId, WeightGroupKind, WeightGroupMember,
};
use atlas_model_api::ModelError;

use crate::{
    Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, Qwen4LayerKind,
    names::{DRAFT_PREFIX, LANGUAGE_MODEL_PREFIX, layer_prefix},
};

mod draft;
mod packed;

/// One declared text tensor: its checkpoint name, stored shape and dtype, and
/// the role it plays in its weight group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qwen4TensorEntry {
    name: String,
    shape: Vec<u64>,
    dtype: StoredDType,
    role: TensorRole,
    quantization: Option<QuantizationMetadata>,
    packed_layout: Option<PackedTensorLayout>,
}

impl Qwen4TensorEntry {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[must_use]
    pub const fn dtype(&self) -> StoredDType {
        self.dtype
    }
    #[must_use]
    pub const fn role(&self) -> TensorRole {
        self.role
    }
    #[must_use]
    pub const fn quantization(&self) -> Option<&QuantizationMetadata> {
        self.quantization.as_ref()
    }
    #[must_use]
    pub const fn packed_layout(&self) -> Option<&PackedTensorLayout> {
        self.packed_layout.as_ref()
    }
    #[must_use]
    pub fn spec(&self) -> TensorSpec {
        let id = TensorId::from_name(&self.name);
        match &self.packed_layout {
            Some(layout) => TensorSpec::new_packed(
                id,
                self.name.clone(),
                self.shape.clone(),
                self.dtype,
                self.quantization.clone(),
                layout.clone(),
            ),
            None => TensorSpec::new(
                id,
                self.name.clone(),
                self.shape.clone(),
                self.dtype,
                self.quantization.clone(),
            ),
        }
    }
}

/// Every declared tensor and weight group of a model, built in one pass so the
/// inventory and the groups cannot disagree about names or roles.
pub(crate) struct Declaration {
    pub(crate) entries: Vec<Qwen4TensorEntry>,
    groups: Vec<(WeightGroupKind, Vec<WeightGroupMember>)>,
    format: Qwen4ExpertFormat,
    int8: Qwen4DenseInt8,
    // Row scales of the int8 matrices declared since the last group; they join
    // that group after its weights.
    pending_scales: Vec<WeightGroupMember>,
}

impl Declaration {
    pub(crate) fn new(config: &Qwen4Config, format: Qwen4ExpertFormat) -> Result<Self, ModelError> {
        Self::with_int8(config, format, &Qwen4DenseInt8::none())
    }

    pub(crate) fn with_int8(
        config: &Qwen4Config,
        format: Qwen4ExpertFormat,
        int8: &Qwen4DenseInt8,
    ) -> Result<Self, ModelError> {
        Self::build(config, format, int8, false)
    }

    /// Declares the draft head's tensors and groups after the trunk when
    /// `draft` is set.
    pub(crate) fn build(
        config: &Qwen4Config,
        format: Qwen4ExpertFormat,
        int8: &Qwen4DenseInt8,
        draft: bool,
    ) -> Result<Self, ModelError> {
        match config.validate() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let mut declaration = Self {
            entries: Vec::new(),
            groups: Vec::new(),
            format,
            int8: int8.clone(),
            pending_scales: Vec::new(),
        };
        match declaration.declare_all(config, draft) {
            Ok(()) => Ok(declaration),
            Err(error) => Err(error),
        }
    }

    /// Declares a tensor and returns the whole-tensor member for it.
    pub(crate) fn tensor(
        &mut self,
        name: String,
        shape: &[u64],
        dtype: StoredDType,
        role: TensorRole,
    ) -> WeightGroupMember {
        self.declare(name, shape, dtype, role, None, None)
    }

    /// Declares a tensor with optional quantization metadata and packed layout.
    pub(crate) fn declare(
        &mut self,
        name: String,
        shape: &[u64],
        dtype: StoredDType,
        role: TensorRole,
        quantization: Option<QuantizationMetadata>,
        packed_layout: Option<PackedTensorLayout>,
    ) -> WeightGroupMember {
        let member = WeightGroupMember::new(TensorId::from_name(&name), role);
        self.entries.push(Qwen4TensorEntry {
            name,
            shape: shape.to_vec(),
            dtype,
            role,
            quantization,
            packed_layout,
        });
        member
    }

    pub(crate) fn bf16(
        &mut self,
        name: String,
        shape: &[u64],
        role: TensorRole,
    ) -> WeightGroupMember {
        self.tensor(name, shape, StoredDType::Bf16, role)
    }

    /// Declares the dense matrix `{base}.weight` as BF16, or as `{base}.qweight`
    /// I8 with its `{base}.scales` F32 row scale when `base` is selected.
    pub(crate) fn dense(
        &mut self,
        base: String,
        shape: &[u64],
        role: TensorRole,
    ) -> WeightGroupMember {
        if !self.int8.contains(&base) || base.starts_with(DRAFT_PREFIX) {
            return self.bf16(format!("{base}.weight"), shape, role);
        }
        let scale_name = format!("{base}.scales");
        let quantization = QuantizationMetadata::new_block(
            [1, shape[1] as u32],
            Some(TensorId::from_name(&scale_name)),
        );
        let weight = self.declare(
            format!("{base}.qweight"),
            shape,
            StoredDType::I8,
            role,
            Some(quantization),
            None,
        );
        let scale = self.tensor(
            scale_name,
            &shape[..1],
            StoredDType::F32,
            TensorRole::RowScale,
        );
        self.pending_scales.push(scale);
        weight
    }

    pub(crate) fn group(&mut self, kind: WeightGroupKind, mut members: Vec<WeightGroupMember>) {
        members.append(&mut self.pending_scales);
        self.groups.push((kind, members));
    }

    pub(crate) fn weight_groups(&self) -> Vec<WeightGroup> {
        self.groups
            .iter()
            .enumerate()
            .map(|(index, (kind, members))| {
                WeightGroup::new(
                    WeightGroupId::new(index as u64),
                    kind.clone(),
                    members.clone(),
                )
            })
            .collect()
    }

    pub(crate) fn specs(&self) -> BTreeMap<TensorId, TensorSpec> {
        self.entries
            .iter()
            .map(|entry| (TensorId::from_name(&entry.name), entry.spec()))
            .collect()
    }

    fn declare_all(&mut self, config: &Qwen4Config, draft: bool) -> Result<(), ModelError> {
        let hidden = u64::from(config.hidden_size());
        let vocabulary = u64::from(config.vocabulary_size());
        let embedding = self.bf16(
            format!("{LANGUAGE_MODEL_PREFIX}embed_tokens.weight"),
            &[vocabulary, hidden],
            TensorRole::Weight,
        );
        self.group(WeightGroupKind::Embedding, vec![embedding]);
        let geometries = match config.ngram_geometries() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        for layer in 0..config.layers() {
            let geometry = geometries.iter().find(|value| value.layer() == layer);
            let kind = config
                .layer_kind(layer)
                .unwrap_or(Qwen4LayerKind::IndexedAttention);
            self.declare_layer(
                config,
                &layer_prefix(layer),
                layer,
                kind,
                geometry,
                self.format,
            );
        }
        let mixer = self.hyper_connection(
            config,
            &format!("{LANGUAGE_MODEL_PREFIX}hyper_connection_mixer."),
            false,
        );
        self.group(WeightGroupKind::StreamCollapse, mixer);
        let head = self.dense(
            "lm_head".to_owned(),
            &[vocabulary, hidden],
            TensorRole::Weight,
        );
        self.group(WeightGroupKind::LanguageModelHead, vec![head]);
        if draft {
            self.declare_draft(config);
        }
        Ok(())
    }

    fn declare_layer(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
        layer: u32,
        kind: Qwen4LayerKind,
        ngram: Option<&crate::NgramGeometry>,
        format: Qwen4ExpertFormat,
    ) {
        if let Some(geometry) = ngram {
            self.declare_ngram(config, prefix, layer, geometry);
        }
        let attention_hc =
            self.hyper_connection(config, &format!("{prefix}attn_hyper_connection."), true);
        self.group(
            WeightGroupKind::HyperConnection {
                layer,
                site: HyperConnectionSite::Attention,
            },
            attention_hc,
        );
        match kind {
            Qwen4LayerKind::LinearAttention => {
                let members = self.linear_attention(config, prefix);
                self.group(WeightGroupKind::TokenMixer { layer }, members);
            }
            Qwen4LayerKind::IndexedAttention => {
                let members = self.indexed_attention(config, prefix);
                self.group(WeightGroupKind::Attention { layer }, members);
            }
        }
        let feed_forward_hc =
            self.hyper_connection(config, &format!("{prefix}mlp_hyper_connection."), true);
        self.group(
            WeightGroupKind::HyperConnection {
                layer,
                site: HyperConnectionSite::FeedForward,
            },
            feed_forward_hc,
        );
        self.declare_moe(config, prefix, layer, format);
    }

    fn hyper_connection(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
        inject: bool,
    ) -> Vec<WeightGroupMember> {
        let streams = u64::from(config.hyper_connection_streams());
        let rank = u64::from(config.hyper_connection_rank());
        let width = streams * u64::from(config.hidden_size());
        let mut members = vec![
            self.bf16(
                format!("{prefix}hc_norm.weight"),
                &[width],
                TensorRole::HyperConnectionNormalization,
            ),
            self.dense(
                format!("{prefix}input_mix_weight_down"),
                &[rank, width],
                TensorRole::HyperConnectionDownWeight,
            ),
            self.dense(
                format!("{prefix}input_mix_weight_up"),
                &[width, rank],
                TensorRole::HyperConnectionUpWeight,
            ),
        ];
        if inject {
            members.push(self.bf16(
                format!("{prefix}block_inject_weight.weight"),
                &[streams, width],
                TensorRole::HyperConnectionInjectWeight,
            ));
        }
        members
    }

    fn declare_moe(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
        layer: u32,
        format: Qwen4ExpertFormat,
    ) {
        let hidden = u64::from(config.hidden_size());
        let experts = u64::from(config.experts());
        let shared = u64::from(config.shared_expert_intermediate_size());
        let router = self.dense(
            format!("{prefix}mlp.gate"),
            &[experts, hidden],
            TensorRole::Weight,
        );
        self.group(WeightGroupKind::Router { layer }, vec![router]);
        let shared_members = vec![
            self.dense(
                format!("{prefix}mlp.shared_expert.gate_proj"),
                &[shared, hidden],
                TensorRole::ExpertGateWeight,
            ),
            self.dense(
                format!("{prefix}mlp.shared_expert.up_proj"),
                &[shared, hidden],
                TensorRole::ExpertUpWeight,
            ),
            self.dense(
                format!("{prefix}mlp.shared_expert.down_proj"),
                &[hidden, shared],
                TensorRole::ExpertDownWeight,
            ),
            self.bf16(
                format!("{prefix}mlp.shared_expert_gate.weight"),
                &[1, hidden],
                TensorRole::SharedExpertGateWeight,
            ),
        ];
        self.group(WeightGroupKind::SharedExpert { layer }, shared_members);
        match format {
            Qwen4ExpertFormat::Bf16 => self.declare_bf16_experts(config, prefix, layer),
            Qwen4ExpertFormat::PackedE2m1 => self.declare_packed_experts(config, prefix, layer),
        }
    }

    fn declare_bf16_experts(&mut self, config: &Qwen4Config, prefix: &str, layer: u32) {
        let hidden = u64::from(config.hidden_size());
        let experts = u64::from(config.experts());
        let intermediate = u64::from(config.moe_intermediate_size());
        let gate_up = self.bf16(
            format!("{prefix}mlp.experts.gate_up_proj"),
            &[experts, 2 * intermediate, hidden],
            TensorRole::ExpertGateUpWeight,
        );
        let down = self.bf16(
            format!("{prefix}mlp.experts.down_proj"),
            &[experts, hidden, intermediate],
            TensorRole::ExpertDownWeight,
        );
        for expert in 0..config.experts() {
            let index = u64::from(expert);
            self.group(
                WeightGroupKind::Expert { layer, expert },
                vec![
                    WeightGroupMember::slice(gate_up.tensor(), gate_up.role(), index),
                    WeightGroupMember::slice(down.tensor(), down.role(), index),
                ],
            );
        }
    }
}
