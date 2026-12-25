use super::*;
use atlas_core::RecurrenceArithmetic;

/// The reference runs in order: the setting is stored and changes no result.
impl RecurrenceArithmeticBackend for ReferenceDeviceMemory {
    fn set_recurrence_arithmetic(&mut self, arithmetic: RecurrenceArithmetic) {
        self.recurrence_arithmetic = arithmetic;
    }

    fn recurrence_arithmetic(&self) -> RecurrenceArithmetic {
        self.recurrence_arithmetic
    }
}
