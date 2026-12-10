use crate::DeviceMemoryBackend;
use atlas_core::Summation;

/// Backend state selecting the order in which long reductions add their terms.
///
/// The order defaults to `Summation::Sequential`. In `Summation::Parallel` the
/// Qwen4 kernels use the fixed parallel order for: every sequential linear
/// (`SequentialLinearExecutionBackend`, `SequentialLinearGroupBackend`,
/// `GluLinearGatedAddBackend`) and, inside the low-rank hyper-connection mix
/// (`LowRankHyperConnectionExecutionBackend`), the down, inject and up
/// projections and the sum of squares of its RMS norm. Every other operation
/// is unaffected.
pub trait SummationOrderBackend: DeviceMemoryBackend {
    fn set_summation(&mut self, summation: Summation);

    fn summation(&self) -> Summation;
}
