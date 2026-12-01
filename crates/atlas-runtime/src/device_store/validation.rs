use super::*;

impl<A: DeviceAllocation> DeviceStore<A> {
    pub(super) fn validate_staged_group(
        &self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
        staged: &StagedDeviceWeightGroup<A>,
    ) -> Result<CommittedTotals, DeviceStoreError> {
        if staged.group_id != group {
            return Err(DeviceStoreError::StagedGroupMismatch {
                requested_group: group,
                staged_group: staged.group_id,
            });
        }
        let reservation = match self.reservation {
            Some(value) if value.group == group => value,
            Some(value) => {
                return Err(DeviceStoreError::ReservationGroupMismatch {
                    requested_group: group,
                    active_group: value.group,
                });
            }
            None => return Err(DeviceStoreError::MissingReservation { group }),
        };
        if self.groups.contains_key(&group) {
            return Err(DeviceStoreError::GroupAlreadyResident { group });
        }

        // Allocation totals are derived from the allocations themselves, never
        // from the tensor count.
        let mut allocation_bytes = 0_u64;
        let device = self.device;
        for (index, owned) in staged.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(DeviceStoreError::AllocationReleased { group, index });
            }
            let actual_device = owned.allocation.device_id();
            if actual_device != device {
                return Err(DeviceStoreError::AllocationDeviceMismatch {
                    group,
                    index,
                    expected: device,
                    actual: actual_device,
                });
            }
            let actual = owned.allocation.byte_len();
            if actual != owned.byte_len {
                return Err(DeviceStoreError::AllocationByteMismatch {
                    group,
                    index,
                    expected: owned.byte_len,
                    actual,
                });
            }
            allocation_bytes = match allocation_bytes.checked_add(owned.byte_len) {
                Some(value) => value,
                None => return Err(DeviceStoreError::GroupByteOverflow { group }),
            };
        }
        if staged.allocations.is_empty() {
            return Err(DeviceStoreError::GroupHasNoAllocations { group });
        }
        if allocation_bytes != reservation.bytes {
            return Err(DeviceStoreError::ReservationByteMismatch {
                group,
                reserved: reservation.bytes,
                staged: allocation_bytes,
            });
        }

        let mut seen = BTreeSet::new();
        let mut tensor_bytes = 0_u64;
        // Spans are collected per allocation so that tensors sharing one
        // allocation can be checked for overlap after their individual bounds
        // are known to be valid.
        let mut spans_by_allocation = BTreeMap::<usize, Vec<(u64, u64, TensorId)>>::new();
        for tensor in &staged.tensors {
            if !seen.insert(tensor.tensor_id) {
                return Err(DeviceStoreError::DuplicateTensor {
                    group,
                    tensor: tensor.tensor_id,
                });
            }
            if tensor.device_id != device {
                return Err(DeviceStoreError::TensorDeviceMismatch {
                    group,
                    tensor: tensor.tensor_id,
                    expected: device,
                    actual: tensor.device_id,
                });
            }
            let owned = match staged.allocations.get(tensor.span.allocation_index) {
                Some(value) => value,
                None => {
                    return Err(DeviceStoreError::MissingAllocation {
                        group,
                        tensor: tensor.tensor_id,
                        allocation_index: tensor.span.allocation_index,
                    });
                }
            };
            if tensor.span.length != tensor.byte_len {
                return Err(DeviceStoreError::SpanLengthMismatch {
                    group,
                    tensor: tensor.tensor_id,
                    expected: tensor.byte_len,
                    actual: tensor.span.length,
                });
            }
            let end = match tensor.span.offset.checked_add(tensor.span.length) {
                Some(value) => value,
                None => {
                    return Err(DeviceStoreError::SpanOverflow {
                        group,
                        tensor: tensor.tensor_id,
                        offset: tensor.span.offset,
                        length: tensor.span.length,
                    });
                }
            };
            if end > owned.byte_len {
                return Err(DeviceStoreError::SpanOutOfBounds {
                    group,
                    tensor: tensor.tensor_id,
                    offset: tensor.span.offset,
                    length: tensor.span.length,
                    allocation_bytes: owned.byte_len,
                });
            }
            spans_by_allocation
                .entry(tensor.span.allocation_index)
                .or_default()
                .push((tensor.span.offset, end, tensor.tensor_id));
            tensor_bytes = match tensor_bytes.checked_add(tensor.byte_len) {
                Some(value) => value,
                None => return Err(DeviceStoreError::GroupByteOverflow { group }),
            };
        }
        for (allocation_index, mut spans) in spans_by_allocation {
            spans.sort_by_key(|(start, end, _)| (*start, *end));
            let mut highest_end = 0_u64;
            let mut highest_tensor: Option<TensorId> = None;
            for (start, end, tensor) in spans {
                if let Some(previous) = highest_tensor
                    && start < highest_end
                {
                    return Err(DeviceStoreError::OverlappingSpans {
                        group,
                        allocation_index,
                        first: previous,
                        second: tensor,
                    });
                }
                if highest_tensor.is_none() || end > highest_end {
                    highest_end = end;
                    highest_tensor = Some(tensor);
                }
            }
        }
        if seen != *expected_tensors {
            return Err(DeviceStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: seen.len(),
            });
        }
        if tensor_bytes != expected_tensor_bytes {
            return Err(DeviceStoreError::TensorByteMismatch {
                group,
                expected: expected_tensor_bytes,
                actual: tensor_bytes,
            });
        }
        let next_resident = match self.resident_bytes.checked_add(allocation_bytes) {
            Some(value) => value,
            None => return Err(DeviceStoreError::GroupByteOverflow { group }),
        };
        Ok(CommittedTotals {
            allocation_bytes,
            tensor_bytes,
            next_resident,
        })
    }

    pub(crate) fn validate_complete_group(
        &self,
        group: WeightGroupId,
        expected_tensors: &BTreeSet<TensorId>,
        expected_tensor_bytes: u64,
    ) -> Result<(), DeviceStoreError> {
        let stored = match self.groups.get(&group) {
            Some(value) => value,
            None => return Err(DeviceStoreError::MissingGroup { group }),
        };
        let actual: BTreeSet<TensorId> = stored.tensors.keys().copied().collect();
        if actual != *expected_tensors {
            return Err(DeviceStoreError::MembershipMismatch {
                group,
                expected: expected_tensors.len(),
                actual: actual.len(),
            });
        }
        if stored.tensor_bytes != expected_tensor_bytes {
            return Err(DeviceStoreError::TensorByteMismatch {
                group,
                expected: expected_tensor_bytes,
                actual: stored.tensor_bytes,
            });
        }
        for (index, owned) in stored.allocations.iter().enumerate() {
            if owned.allocation.is_released() {
                return Err(DeviceStoreError::AllocationReleased { group, index });
            }
        }
        Ok(())
    }
}
