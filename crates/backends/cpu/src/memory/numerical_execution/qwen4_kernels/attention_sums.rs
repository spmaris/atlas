use super::*;
use atlas_core::AttentionSums;

/// The reference sums in order: the setting is stored and changes no result.
impl AttentionSumsBackend for ReferenceDeviceMemory {
    fn set_attention_sums(&mut self, sums: AttentionSums) {
        self.attention_sums = sums;
    }

    fn attention_sums(&self) -> AttentionSums {
        self.attention_sums
    }
}
