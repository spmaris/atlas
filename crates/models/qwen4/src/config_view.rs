use crate::Qwen4Config;

impl Qwen4Config {
    #[must_use]
    pub const fn hidden_size(&self) -> u32 {
        self.text.hidden_size
    }
    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.text.num_hidden_layers
    }
    #[must_use]
    pub const fn vocabulary_size(&self) -> u32 {
        self.text.vocab_size
    }
    #[must_use]
    pub const fn eos_token_id(&self) -> u32 {
        self.text.eos_token_id
    }
    #[must_use]
    pub const fn pad_token_id(&self) -> Option<u32> {
        self.text.pad_token_id
    }
    #[must_use]
    pub const fn rms_norm_eps(&self) -> f32 {
        self.text.rms_norm_eps
    }
    #[must_use]
    pub const fn attention_heads(&self) -> u32 {
        self.text.num_attention_heads
    }
    #[must_use]
    pub const fn key_value_heads(&self) -> u32 {
        self.text.num_key_value_heads
    }
    #[must_use]
    pub const fn head_dim(&self) -> u32 {
        self.text.head_dim
    }
    #[must_use]
    pub const fn rope_theta(&self) -> f64 {
        self.text.rope_parameters.rope_theta
    }
    /// Width of the rotated prefix of each head (`head_dim` times the partial
    /// rotary factor); exact after validation.
    #[must_use]
    pub fn rotary_dim(&self) -> u32 {
        (f64::from(self.text.head_dim) * self.text.rope_parameters.partial_rotary_factor) as u32
    }
    #[must_use]
    pub const fn linear_conv_kernel(&self) -> u32 {
        self.text.linear_conv_kernel_dim
    }
    #[must_use]
    pub const fn linear_key_heads(&self) -> u32 {
        self.text.linear_num_key_heads
    }
    #[must_use]
    pub const fn linear_value_heads(&self) -> u32 {
        self.text.linear_num_value_heads
    }
    #[must_use]
    pub const fn linear_key_head_dim(&self) -> u32 {
        self.text.linear_key_head_dim
    }
    #[must_use]
    pub const fn linear_value_head_dim(&self) -> u32 {
        self.text.linear_value_head_dim
    }
    #[must_use]
    pub const fn experts(&self) -> u32 {
        self.text.num_experts
    }
    #[must_use]
    pub const fn top_k(&self) -> u32 {
        self.text.num_experts_per_tok
    }
    #[must_use]
    pub const fn moe_intermediate_size(&self) -> u32 {
        self.text.moe_intermediate_size
    }
    #[must_use]
    pub const fn shared_expert_intermediate_size(&self) -> u32 {
        self.text.shared_expert_intermediate_size
    }
    #[must_use]
    pub const fn hyper_connection_streams(&self) -> u32 {
        self.text.hc_count
    }
    #[must_use]
    pub const fn hyper_connection_rank(&self) -> u32 {
        self.text.hc_lowrank
    }
    /// One-indexed ids of the layers that carry an n-gram embedding.
    #[must_use]
    pub fn ngram_layer_ids(&self) -> &[u32] {
        &self.text.ple_layer_ids
    }
}

impl Qwen4Config {
    #[must_use]
    pub const fn max_context(&self) -> u32 {
        match self.text.max_position_embeddings {
            Some(rows) => rows,
            None => u32::MAX,
        }
    }

    #[must_use]
    pub const fn indexer(&self) -> atlas_core::GroupedIndexer {
        atlas_core::GroupedIndexer {
            heads: self.text.indexer_n_heads,
            head_dim: self.text.indexer_head_dim,
            ratio: self.text.indexer_compress_ratio,
            budget: self.text.indexer_budget,
        }
    }
}
