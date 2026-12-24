use crate::DeviceMemoryBackend;
use atlas_core::AttentionSums;

/// Backend state selecting how grouped attention (`GroupedAttentionExecutionBackend`)
/// sums over the keys.
///
/// It defaults to `AttentionSums::Ordered`. In `AttentionSums::Split` a token's bits
/// may differ from `Ordered` but depend on its inputs, its cache and its own key count
/// only, never on the tokens it shares a call with, so the setting may stay on while
/// decoding. A backend without such a kernel accepts it and sums in order.
pub trait AttentionSumsBackend: DeviceMemoryBackend {
    fn set_attention_sums(&mut self, sums: AttentionSums);

    fn attention_sums(&self) -> AttentionSums;
}
