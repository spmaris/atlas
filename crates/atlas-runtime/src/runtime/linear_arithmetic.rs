//! Exact or fast linear kernels. Fast applies only while a prompt is read; the
//! backend is `Precise` everywhere else, so decode bits never depend on how
//! many sequences share a step.

use super::*;
use atlas_backend::ModelBackend;
use atlas_core::LinearArithmetic;

impl<B: ModelBackend> Runtime<B> {
    #[must_use]
    pub fn with_linear_arithmetic(mut self, arithmetic: LinearArithmetic) -> Self {
        self.set_linear_arithmetic(arithmetic);
        self
    }

    /// The arithmetic of later prompt reads. Switch only between token
    /// streams, not within one.
    pub fn set_linear_arithmetic(&mut self, arithmetic: LinearArithmetic) {
        self.linear_arithmetic = arithmetic;
    }

    /// The requested arithmetic, not the backend's current state.
    #[must_use]
    pub fn linear_arithmetic(&self) -> LinearArithmetic {
        self.linear_arithmetic
    }

    /// Runs `read`, a prompt walk, with the backend in the requested
    /// arithmetic; the backend is `Precise` again however `read` ends.
    pub(super) fn with_prompt_arithmetic<T>(
        &mut self,
        read: impl FnOnce(&mut Self) -> Result<T, RuntimeError>,
    ) -> Result<T, RuntimeError> {
        self.device_memory
            .set_linear_arithmetic(self.linear_arithmetic);
        let result = read(self);
        self.device_memory
            .set_linear_arithmetic(LinearArithmetic::Precise);
        result
    }
}
