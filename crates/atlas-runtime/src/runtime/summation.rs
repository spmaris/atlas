//! Opt-in order in which the Qwen4 kernels add long reductions.
//!
//! The order is backend state; the runtime owns the decision to enable the
//! parallel order because it is defined only for the 4-bit expert pack.

use super::*;
use crate::ParallelSummationRequiresPack;
use atlas_backend::SummationOrderBackend;
use atlas_core::Summation;

impl<B: SummationOrderBackend> Runtime<B> {
    /// Selects the summation order of the backend's long reductions.
    /// `Sequential` is always accepted; `Parallel` is refused unless the plan's
    /// routed groups hold packed 4-bit experts. Call it before the first token.
    pub fn with_summation(mut self, summation: Summation) -> Result<Self, RuntimeError> {
        self.set_summation(summation)?;
        Ok(self)
    }

    /// `with_summation` on a built runtime, with the same refusal. Switch only
    /// between tokens streams, not within one.
    pub fn set_summation(&mut self, summation: Summation) -> Result<(), RuntimeError> {
        if summation == Summation::Parallel && !self.plan.holds_packed_experts() {
            return Err(RuntimeError::ParallelSummationRequiresPack(
                ParallelSummationRequiresPack,
            ));
        }
        self.device_memory.set_summation(summation);
        Ok(())
    }

    #[must_use]
    pub fn summation(&self) -> Summation {
        self.device_memory.summation()
    }
}
