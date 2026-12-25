use atlas_core::StoredDType;

use crate::numerical::{check_mut, check_reads, checked_eps, float_weight_bytes, span_bytes};
use crate::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut, DeviceId,
    NumericalOperand, NumericalPrimitive,
};

const PRIMITIVE: NumericalPrimitive = NumericalPrimitive::EngramGate;

/// Shape of the gated Engram add of one token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngramGateGeometry {
    streams: u64,
    hidden: u64,
    epsilon: f32,
    weight_dtype: StoredDType,
    stream_bytes: u64,
    projected_bytes: u64,
    weight_bytes: u64,
}

impl EngramGateGeometry {
    pub fn new(
        streams: u64,
        hidden: u64,
        epsilon: f32,
        weight_dtype: StoredDType,
    ) -> Result<Self, BackendError> {
        match checked_eps(epsilon, PRIMITIVE) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let element = match float_weight_bytes(weight_dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let sizes = (
            span_bytes(&[streams, hidden], 4, PRIMITIVE),
            span_bytes(&[streams.saturating_add(1), hidden], 4, PRIMITIVE),
            span_bytes(&[streams, hidden], element, PRIMITIVE),
        );
        match sizes {
            (Ok(stream_bytes), Ok(projected_bytes), Ok(weight_bytes)) => Ok(Self {
                streams,
                hidden,
                epsilon,
                weight_dtype,
                stream_bytes,
                projected_bytes,
                weight_bytes,
            }),
            (Err(error), ..) | (_, Err(error), _) | (_, _, Err(error)) => Err(error),
        }
    }

    #[must_use]
    pub const fn streams(&self) -> u64 {
        self.streams
    }
    #[must_use]
    pub const fn hidden(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub const fn epsilon(&self) -> f32 {
        self.epsilon
    }
    #[must_use]
    pub const fn weight_dtype(&self) -> StoredDType {
        self.weight_dtype
    }
    /// Bytes of the F32 `[streams, hidden]` input and output.
    #[must_use]
    pub const fn stream_bytes(&self) -> u64 {
        self.stream_bytes
    }
    /// Bytes of the F32 `[streams + 1, hidden]` keys and value.
    #[must_use]
    pub const fn projected_bytes(&self) -> u64 {
        self.projected_bytes
    }
    /// Bytes of each `[streams, hidden]` weight.
    #[must_use]
    pub const fn weight_bytes(&self) -> u64 {
        self.weight_bytes
    }

    pub fn validate<A: DeviceAllocation>(
        &self,
        device: DeviceId,
        inputs: &EngramGateInputs<'_, A>,
        output: &DeviceAllocationViewMut<'_, A>,
    ) -> Result<(), BackendError> {
        let element = match float_weight_bytes(self.weight_dtype) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let weight = self.weight_bytes;
        match check_reads(
            device,
            &[
                (
                    &inputs.streams,
                    self.stream_bytes,
                    4,
                    NumericalOperand::Streams,
                ),
                (
                    &inputs.projected,
                    self.projected_bytes,
                    4,
                    NumericalOperand::Input,
                ),
                (
                    &inputs.query_weight,
                    weight,
                    element,
                    NumericalOperand::Query,
                ),
            ],
        ) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        if let Some(key) = &inputs.key_weight {
            let operand = NumericalOperand::Key;
            match check_reads(device, &[(key, weight, element, operand)]) {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        check_mut(device, output, self.stream_bytes, NumericalOperand::Output)
    }
}

/// `projected` holds one key row per stream, then the value row all share.
///
/// The gate multiplies the streams by the product of the query and the key
/// weight. Without a `key_weight`, `query_weight` holds that product already.
pub struct EngramGateInputs<'a, A: DeviceAllocation> {
    pub streams: DeviceAllocationView<'a, A>,
    pub projected: DeviceAllocationView<'a, A>,
    pub query_weight: DeviceAllocationView<'a, A>,
    pub key_weight: Option<DeviceAllocationView<'a, A>>,
}
