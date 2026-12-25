//! Which fast kernels ran, so that a quality figure cannot come from a run that missed one.

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_runtime::Runtime;

/// Calls per fast kernel, from process-wide counters: only one test may use the device.
#[derive(Clone, Copy, Debug)]
pub(super) struct FastCalls([(&'static str, u64); 6]);

/// The one of them that decode steps use; the others read prompts.
const DECODE: &str = "decode recurrence";

impl FastCalls {
    pub(super) fn so_far(rt: &Runtime<RocmDeviceMemory>) -> Self {
        let memory = rt.device_memory();
        Self([
            ("prompt attention", memory.fast_attention_engaged()),
            ("int8 linear", memory.fast_linear_engaged()),
            ("recurrence", memory.fused_recurrences_engaged()),
            ("shared expert", memory.fast_glu_engaged()),
            ("routed experts", memory.fast_experts_engaged()),
            (DECODE, memory.fused_recurrence_steps_engaged()),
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

    /// A fast prompt with a precise decode.
    pub(super) fn assert_only_prompt_ran(self) {
        assert!(
            self.0.iter().all(|(name, n)| (*n > 0) != (*name == DECODE)),
            "fast prompt arm: {self:?}"
        );
    }

    pub(super) fn assert_none_ran(self) {
        assert!(self.0.iter().all(|(_, n)| *n == 0), "precise arm: {self:?}");
    }
}
