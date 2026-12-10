use super::*;

/// A Qwen4 sequence state does not belong to the runtime's plan.
#[derive(Debug, Error)]
#[error("Qwen4 state has {layers} layers but the plan has {operations} operations")]
pub struct Qwen4StateMismatch {
    pub layers: usize,
    pub operations: usize,
}
