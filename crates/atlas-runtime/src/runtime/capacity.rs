use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RuntimeDeviceCapacity {
    weights: DeviceStoreCapacity,
    activations: ActivationStoreCapacity,
    kv_caches: KvCacheStoreCapacity,
    total_bytes: u64,
}

impl RuntimeDeviceCapacity {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            weights: DeviceStoreCapacity::new(0),
            activations: ActivationStoreCapacity::new(0),
            kv_caches: KvCacheStoreCapacity::new(0),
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
                kv_caches: KvCacheStoreCapacity::new(0),
                total_bytes,
            }),
            None => Err(crate::RuntimeDeviceCapacityError::PartitionSumOverflow {
                weights: weights.bytes(),
                activations: activations.bytes(),
            }),
        }
    }

    pub fn with_kv_caches(
        self,
        kv_caches: KvCacheStoreCapacity,
    ) -> Result<Self, crate::RuntimeDeviceCapacityError> {
        let partitions = self.total_bytes.saturating_sub(self.kv_caches.bytes());
        match partitions.checked_add(kv_caches.bytes()) {
            Some(total_bytes) => Ok(Self {
                kv_caches,
                total_bytes,
                ..self
            }),
            None => Err(
                crate::RuntimeDeviceCapacityError::KvCachePartitionSumOverflow {
                    partitions,
                    kv_caches: kv_caches.bytes(),
                },
            ),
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
    pub const fn kv_caches(self) -> KvCacheStoreCapacity {
        self.kv_caches
    }

    #[must_use]
    pub const fn total_bytes(self) -> u64 {
        self.total_bytes
    }
}
