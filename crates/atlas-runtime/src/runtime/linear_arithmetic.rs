//! Exact or fast arithmetic. Fast linear kernels apply only while a prompt is
//! read, split attention sums only outside one. In a decode step the linear
//! kernels are `Precise` and a split follows from the token's own key count, so
//! decode bits never depend on how many sequences share a step.

use super::*;
use atlas_backend::ModelBackend;
use atlas_core::{AttentionSums, LinearArithmetic};

impl<B: ModelBackend> Runtime<B> {
    #[must_use]
    pub fn with_linear_arithmetic(mut self, arithmetic: LinearArithmetic) -> Self {
        self.set_linear_arithmetic(arithmetic);
        self
    }

    /// The arithmetic of later prompt reads and of the attention sums of later
    /// decode steps. Switch only between token streams, not within one.
    pub fn set_linear_arithmetic(&mut self, arithmetic: LinearArithmetic) {
        self.linear_arithmetic = arithmetic;
        self.device_memory.set_attention_sums(self.decode_sums());
    }

    fn decode_sums(&self) -> AttentionSums {
        match self.linear_arithmetic {
            LinearArithmetic::Precise => AttentionSums::Ordered,
            LinearArithmetic::Fast => AttentionSums::Split,
        }
    }

    /// The requested arithmetic, not the backend's current state.
    #[must_use]
    pub fn linear_arithmetic(&self) -> LinearArithmetic {
        self.linear_arithmetic
    }

    /// Runs `read`, a prompt walk, with the backend in the requested
    /// arithmetic and ordered attention sums; the backend is `Precise` again
    /// however `read` ends.
    pub(super) fn with_prompt_arithmetic<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        self.device_memory
            .set_linear_arithmetic(self.linear_arithmetic);
        let result = self.with_ordered_sums(read);
        self.device_memory
            .set_linear_arithmetic(LinearArithmetic::Precise);
        result
    }

    /// Runs `read`, which reads prompt tokens, with ordered attention sums; the
    /// decode steps' sums are back however `read` ends.
    pub(super) fn with_ordered_sums<T>(&mut self, read: impl FnOnce(&mut Self) -> T) -> T {
        self.device_memory
            .set_attention_sums(AttentionSums::Ordered);
        let result = read(self);
        self.device_memory.set_attention_sums(self.decode_sums());
        result
    }
}
