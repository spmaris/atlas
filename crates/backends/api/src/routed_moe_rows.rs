use crate::{DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, PackedExpertTable};
use atlas_core::{ActivationPrecision, StoredDType};

/// Most rows `PackedRoutedExpertsBackend::execute_routed_moe_rows` is worth asking for; with more,
/// the separate calls already fill the device.
pub const MAX_ROUTED_MOE_ROWS: usize = 4;

/// A stored `[output, input]` matrix with the row scales an int8 one carries.
pub struct StoredMatrix<'a, A: DeviceAllocation> {
    pub weights: DeviceAllocationView<'a, A>,
    pub row_scales: Option<DeviceAllocationView<'a, A>>,
    pub dtype: StoredDType,
}

/// What a whole sparse-MoE step of several rows reads. `router` is
/// `[table.candidates, hidden]`; `gate` and `up` are `[shared_width, hidden]`, `logit` is
/// `[1, hidden]` and `down` is `[hidden, shared_width]`, all four of the shared expert.
pub struct RoutedMoeRows<'a, A: DeviceAllocation> {
    /// One `hidden`-wide F32 input per row.
    pub inputs: Vec<DeviceAllocationView<'a, A>>,
    pub hidden: u64,
    pub intermediate: u64,
    pub shared_width: u64,
    pub table: &'a PackedExpertTable<A>,
    pub top_k: usize,
    pub precision: ActivationPrecision,
    pub router: StoredMatrix<'a, A>,
    pub gate: StoredMatrix<'a, A>,
    pub up: StoredMatrix<'a, A>,
    pub logit: StoredMatrix<'a, A>,
    pub down: StoredMatrix<'a, A>,
}

/// What that step writes: `outputs` holds the result, everything else is scratch whose contents
/// are unspecified afterwards. Each list has one entry per row.
pub struct RoutedMoeRowsMut<'a, A: DeviceAllocation> {
    /// `rows * table.candidates` F32.
    pub logits: DeviceAllocationViewMut<'a, A>,
    /// `rows * top_k` ids and as many weights.
    pub selection: DeviceAllocationViewMut<'a, A>,
    /// `shared_width` F32 each.
    pub gates: Vec<DeviceAllocationViewMut<'a, A>>,
    /// `shared_width` F32 each.
    pub ups: Vec<DeviceAllocationViewMut<'a, A>>,
    /// One F32 each.
    pub gate_logits: Vec<DeviceAllocationViewMut<'a, A>>,
    /// `top_k * intermediate` F32 each.
    pub activations: Vec<DeviceAllocationViewMut<'a, A>>,
    /// `hidden` F32 each.
    pub outputs: Vec<DeviceAllocationViewMut<'a, A>>,
}
