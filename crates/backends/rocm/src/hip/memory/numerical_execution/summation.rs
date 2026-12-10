use super::*;
use atlas_core::Summation;

/// The bridge's `parallel` argument for the backend's summation order.
pub(super) fn parallel_flag(summation: Summation) -> u32 {
    match summation {
        Summation::Sequential => 0,
        Summation::Parallel => 1,
    }
}

impl SummationOrderBackend for RocmDeviceMemory {
    fn set_summation(&mut self, summation: Summation) {
        self.summation = summation;
    }

    fn summation(&self) -> Summation {
        self.summation
    }
}
