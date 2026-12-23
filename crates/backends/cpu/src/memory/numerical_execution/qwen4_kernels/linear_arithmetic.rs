use super::*;
use atlas_core::LinearArithmetic;

/// The reference has no fast kernel: the setting is stored and every result stays precise.
impl LinearArithmeticBackend for ReferenceDeviceMemory {
    fn set_linear_arithmetic(&mut self, arithmetic: LinearArithmetic) {
        self.linear_arithmetic = arithmetic;
    }

    fn linear_arithmetic(&self) -> LinearArithmetic {
        self.linear_arithmetic
    }
}
