//! Which fast prompt kernels ran, so that a quality figure cannot come from a run that missed one.

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_runtime::Runtime;

/// Calls per fast prompt kernel, from process-wide counters: only one test may use the device.
#[derive(Clone, Copy, Debug)]
pub(super) struct FastCalls([(&'static str, u64); 5]);

impl FastCalls {
    pub(super) fn so_far(rt: &Runtime<RocmDeviceMemory>) -> Self {
        let memory = rt.device_memory();
        Self([
            ("prompt attention", memory.fast_attention_engaged()),
            ("int8 linear", memory.fast_linear_engaged()),
            ("recurrence", memory.fused_recurrences_engaged()),
            ("shared expert", memory.fast_glu_engaged()),
            ("routed experts", memory.fast_experts_engaged()),
        ])
    }

    /// The calls since `self`.
    pub(super) fn since(self, rt: &Runtime<RocmDeviceMemory>) -> Self {
        let mut calls = Self::so_far(rt).0;
        for ((_, now), (_, before)) in calls.iter_mut().zip(self.0) {
            *now -= before;
        }
        Self(calls)
    }

    pub(super) fn assert_all_ran(self) {
        assert!(self.0.iter().all(|(_, n)| *n > 0), "fast arm: {self:?}");
    }

    pub(super) fn assert_none_ran(self) {
        assert!(self.0.iter().all(|(_, n)| *n == 0), "precise arm: {self:?}");
    }
}
