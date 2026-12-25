use crate::DeviceMemoryBackend;
use atlas_core::RecurrenceArithmetic;

/// Backend state selecting the operations of the gated DeltaNet recurrence
/// (`GatedDeltaNetExecutionBackend`).
///
/// It defaults to `RecurrenceArithmetic::Ordered`. In `RecurrenceArithmetic::Fused` a
/// token's bits may differ from `Ordered` but depend on its inputs and its state only,
/// never on the tokens or streams it shares a call with, so the setting may stay on
/// while decoding. A backend without such a kernel accepts it and runs in order.
pub trait RecurrenceArithmeticBackend: DeviceMemoryBackend {
    fn set_recurrence_arithmetic(&mut self, arithmetic: RecurrenceArithmetic);

    fn recurrence_arithmetic(&self) -> RecurrenceArithmetic;
}
