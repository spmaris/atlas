use crate::DeviceMemoryBackend;
use atlas_core::LinearArithmetic;

/// Backend state selecting exact or fast linear kernels.
///
/// It defaults to `LinearArithmetic::Precise`. In `LinearArithmetic::Fast` a
/// backend may compute int8 grouped linears over many inputs
/// (`SequentialLinearGroupBackend`) and the down and up matrices of int8
/// hyper-connection mixes (`LowRankHyperConnectionExecutionBackend`) with
/// per-block int8 activations. Bits then differ from `Precise`, and those of a
/// grouped linear depend on how many inputs share a call. `Fast` may also
/// compute large calls of the routed experts (`execute_routed_experts_rows`
/// with its large scratch, which callers give from
/// [`FAST_LARGE_ROUTED_ROWS`](crate::FAST_LARGE_ROUTED_ROWS) rows) with F16
/// activations in a different summation order. Smaller calls stay exact, so a
/// token's expert bits can depend on how many rows share its call. `Fast` may
/// also run the recurrence of `GatedDeltaNetExecutionBackend` in fused
/// operations with a different summation order, in
/// `execute_gated_delta_net_rows` calls of 4 or more tokens. Its calls of 1 to
/// 3 tokens, its calls with snapshots and its calls over several streams stay
/// exact. `Fast` may also compute grouped attention, at every call size, from
/// F16 copies of its operands; a token's bits then do not depend on the other
/// tokens of the call. `Fast` may also compute the shared expert's tail
/// (`execute_glu_linear_gated_add_rows`) over 17 or more tokens with F16
/// activations in a different summation order. A backend without a fast kernel
/// accepts the setting and computes precisely.
pub trait LinearArithmeticBackend: DeviceMemoryBackend {
    fn set_linear_arithmetic(&mut self, arithmetic: LinearArithmetic);

    fn linear_arithmetic(&self) -> LinearArithmetic;
}
