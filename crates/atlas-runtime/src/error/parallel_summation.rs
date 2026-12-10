use super::*;

/// `Summation::Parallel` was requested for a plan whose routed groups do not
/// hold packed 4-bit experts; the parallel order is defined only for the pack.
#[derive(Debug, Error)]
#[error("parallel summation requires a plan whose routed groups hold packed 4-bit experts")]
pub struct ParallelSummationRequiresPack;
