use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeDeviceCapacity {
    weights: DeviceStoreCapacity,
    activations: ActivationStoreCapacity,
    total_bytes: u64,
}

impl RuntimeDeviceCapacity {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            weights: DeviceStoreCapacity::new(0),
            activations: ActivationStoreCapacity::new(0),
            total_bytes: 0,
        }
    }

    pub fn new(
        weights: DeviceStoreCapacity,
        activations: ActivationStoreCapacity,
    ) -> Result<Self, crate::RuntimeDeviceCapacityError> {
        match weights.bytes().checked_add(activations.bytes()) {
            Some(total_bytes) => Ok(Self {
                weights,
                activations,
                total_bytes,
            }),
            None => Err(crate::RuntimeDeviceCapacityError::PartitionSumOverflow {
                weights: weights.bytes(),
                activations: activations.bytes(),
            }),
        }
    }

    #[must_use]
    pub const fn weights(self) -> DeviceStoreCapacity {
        self.weights
    }

    #[must_use]
    pub const fn activations(self) -> ActivationStoreCapacity {
        self.activations
    }

    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.total_bytes
    }
}
