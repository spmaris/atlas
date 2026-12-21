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

unsafe extern "C" {
    fn atlas_hip_flow_early_engaged_v1() -> u64;
}

impl RocmDeviceMemory {
    /// Gated launches in this process so far whose early wait was relaxed (an early-gated kernel started its
    /// predecessor-independent loads before the predecessor finished). For tests that must prove the early path ran.
    #[doc(hidden)]
    #[must_use]
    pub fn flow_early_gates_engaged(&self) -> u64 {
        // SAFETY: reads a host counter under the flow lock; no pointers cross the boundary.
        unsafe { atlas_hip_flow_early_engaged_v1() }
    }
}
