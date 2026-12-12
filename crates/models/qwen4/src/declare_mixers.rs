use atlas_core::{StoredDType, TensorRole, WeightGroupKind, WeightGroupMember};

use crate::{NgramGeometry, Qwen4Config, declare::Declaration};

impl Declaration {
    pub(crate) fn linear_attention(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
    ) -> Vec<WeightGroupMember> {
        let hidden = u64::from(config.hidden_size());
        let key_heads = u64::from(config.linear_key_heads());
        let value_heads = u64::from(config.linear_value_heads());
        let key_dim = u64::from(config.linear_key_head_dim());
        let value_dim = u64::from(config.linear_value_head_dim());
        let qkv = 2 * key_heads * key_dim + value_heads * value_dim;
        let kernel = u64::from(config.linear_conv_kernel());
        let p = format!("{prefix}linear_attn.");
        vec![
            self.bf16(
                format!("{p}A_log"),
                &[value_heads],
                TensorRole::LinearAttentionDecayLog,
            ),
            self.bf16(
                format!("{p}dt_bias"),
                &[value_heads],
                TensorRole::LinearAttentionDecayBias,
            ),
            self.bf16(
                format!("{p}conv1d.weight"),
                &[qkv, 1, kernel],
                TensorRole::LinearAttentionConvWeight,
            ),
            self.bf16(
                format!("{p}in_proj_a.weight"),
                &[value_heads, hidden],
                TensorRole::LinearAttentionDecayInputWeight,
            ),
            self.bf16(
                format!("{p}in_proj_b.weight"),
                &[value_heads, hidden],
                TensorRole::LinearAttentionBetaWeight,
            ),
            self.dense(
                format!("{p}in_proj_qkv"),
                &[qkv, hidden],
                TensorRole::LinearAttentionQkvWeight,
            ),
            self.dense(
                format!("{p}in_proj_z"),
                &[value_heads * value_dim, hidden],
                TensorRole::LinearAttentionGateWeight,
            ),
            self.bf16(
                format!("{p}norm.weight"),
                &[value_dim],
                TensorRole::LinearAttentionOutputNormalization,
            ),
            self.dense(
                format!("{p}out_proj"),
                &[hidden, value_heads * value_dim],
                TensorRole::LinearAttentionOutputWeight,
            ),
        ]
    }

    pub(crate) fn indexed_attention(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
    ) -> Vec<WeightGroupMember> {
        let hidden = u64::from(config.hidden_size());
        let heads = u64::from(config.attention_heads());
        let kv_heads = u64::from(config.key_value_heads());
        let head_dim = u64::from(config.head_dim());
        let index_dim = u64::from(config.text.indexer_head_dim);
        let index_heads = u64::from(config.text.indexer_n_heads + config.text.indexer_kv_heads);
        let p = format!("{prefix}self_attn.");
        vec![
            self.dense(
                format!("{p}q_proj"),
                &[heads * head_dim * 2, hidden],
                TensorRole::AttentionGatedQueryWeight,
            ),
            self.dense(
                format!("{p}k_proj"),
                &[kv_heads * head_dim, hidden],
                TensorRole::AttentionKeyWeight,
            ),
            self.dense(
                format!("{p}v_proj"),
                &[kv_heads * head_dim, hidden],
                TensorRole::AttentionValueWeight,
            ),
            self.dense(
                format!("{p}o_proj"),
                &[hidden, heads * head_dim],
                TensorRole::AttentionOutputWeight,
            ),
            self.bf16(
                format!("{p}q_norm.weight"),
                &[head_dim],
                TensorRole::AttentionQueryHeadNormalization,
            ),
            self.bf16(
                format!("{p}k_norm.weight"),
                &[head_dim],
                TensorRole::AttentionKeyHeadNormalization,
            ),
            self.dense(
                format!("{p}indexer.index_qk_proj"),
                &[index_heads * index_dim, hidden],
                TensorRole::IndexerQueryKeyWeight,
            ),
            self.bf16(
                format!("{p}indexer.q_layernorm.weight"),
                &[index_dim],
                TensorRole::IndexerQueryNormalization,
            ),
            self.bf16(
                format!("{p}indexer.k_layernorm.weight"),
                &[index_dim],
                TensorRole::IndexerKeyNormalization,
            ),
        ]
    }

    /// Declares the n-gram tables as tensors with no weight group, so no
    /// always-resident group can contain them, and groups the small tensors.
    pub(crate) fn declare_ngram(
        &mut self,
        config: &Qwen4Config,
        prefix: &str,
        layer: u32,
        geometry: &NgramGeometry,
    ) {
        let hidden = u64::from(config.hidden_size());
        let width = u64::from(config.hyper_connection_streams()) * hidden;
        let embed = u64::from(config.text.ple_embed_dim);
        let kernel = u64::from(config.text.ple_conv_kernel_size);
        let heads = u64::from(geometry.heads());
        let p = format!("{prefix}ple.");
        let i64_buffer = |name: &str| format!("{p}ple_embedding.{name}");
        let members = vec![
            self.bf16(
                format!("{p}conv1d.weight"),
                &[width, 1, kernel],
                TensorRole::NgramConvWeight,
            ),
            self.dense(
                format!("{p}key_proj"),
                &[width, embed],
                TensorRole::NgramKeyProjectionWeight,
            ),
            self.dense(
                format!("{p}value_proj"),
                &[hidden, embed],
                TensorRole::NgramValueProjectionWeight,
            ),
            self.bf16(
                format!("{p}norm_conv.weight"),
                &[width],
                TensorRole::NgramConvNormalization,
            ),
            self.bf16(
                format!("{p}norm_key.weight"),
                &[width],
                TensorRole::NgramKeyNormalization,
            ),
            self.bf16(
                format!("{p}norm_query.weight"),
                &[width],
                TensorRole::NgramQueryNormalization,
            ),
            self.tensor(
                i64_buffer("layer_multipliers"),
                &[geometry.multipliers().len() as u64],
                StoredDType::I64,
                TensorRole::NgramMultipliers,
            ),
            self.tensor(
                i64_buffer("ngram_heads_offsets"),
                &[heads],
                StoredDType::I64,
                TensorRole::NgramHeadOffsets,
            ),
            self.tensor(
                i64_buffer("ngram_heads_vocab_sizes"),
                &[heads],
                StoredDType::I64,
                TensorRole::NgramHeadVocabularySizes,
            ),
        ];
        self.group(WeightGroupKind::NgramEmbedding { layer }, members);
        for shard in 0..geometry.shards() {
            let table = [geometry.shard_rows(), geometry.row_width()];
            let _ = self.bf16(
                geometry.shard_tensor_name(shard),
                &table,
                TensorRole::NgramTable,
            );
        }
    }
}
