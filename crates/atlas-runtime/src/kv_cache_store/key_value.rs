//! Window access to a shared key-value cache: one row per position serves as
//! key and value, so the extending operation reads the contiguous rows
//! `[first, pending]` (committed tail plus its own pending row) and writes the
//! pending row. Public views stay committed-only.

use super::*;

impl<A: DeviceAllocation> DeviceKvCache<A> {
    fn require_key_value(&self) -> Result<(), KvCacheStoreError> {
        if self.geometry.role == KvCacheRole::KeyValue {
            Ok(())
        } else {
            Err(KvCacheStoreError::KeyValueRoleRequired { id: self.id })
        }
    }
}

impl<A: DeviceAllocation> KvCacheStore<A> {
    pub(crate) fn pending_key_value_rows_view(
        &self,
        id: KvCacheId,
        first_row: u64,
    ) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
        let cache = match self.caches.get(&id) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                    id,
                }));
            }
        };
        match cache.require_key_value() {
            Ok(()) => {}
            Err(error) => return Err(KvCacheViewError::Store(error)),
        }
        let pending = match self.pending_row(id) {
            Ok(value) => value,
            Err(error) => return Err(KvCacheViewError::Store(error)),
        };
        let rows = match pending
            .checked_sub(first_row)
            .and_then(|before| before.checked_add(1))
        {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(
                    KvCacheStoreError::RowRangeInvalid {
                        id,
                        first_row,
                        pending_row: pending,
                    },
                ));
            }
        };
        rows_view(cache, first_row, rows)
    }

    /// The first `rows` committed rows of a `KeyValue` cache, which may hold more.
    pub(crate) fn committed_key_value_rows_view(
        &self,
        id: KvCacheId,
        rows: u64,
    ) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
        let cache = match self.caches.get(&id) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                    id,
                }));
            }
        };
        match cache.require_key_value() {
            Ok(()) => {}
            Err(error) => return Err(KvCacheViewError::Store(error)),
        }
        let committed_rows = cache.committed_rows();
        if rows > committed_rows {
            return Err(KvCacheViewError::Store(
                KvCacheStoreError::CommittedRowRangeExceeded {
                    id,
                    first_row: 0,
                    rows,
                    committed_rows,
                },
            ));
        }
        rows_view(cache, 0, rows)
    }

    /// The allocation and byte offset of the pending row of a `KeyValue`
    /// cache. Guaranteed: the offset starts one whole row that lies inside the
    /// cache span. Not guaranteed: the returned `&mut A` is the whole
    /// allocation, so the caller must bound its own views to one row. It
    /// cannot be a bounded view because several steps (rotary, rounding, fake
    /// quantization) each carve their own view of the same row.
    pub(crate) fn pending_key_value_row_mut(
        &mut self,
        id: KvCacheId,
    ) -> Result<(&mut A, u64), KvCacheViewError> {
        let pending = match self.pending_row(id) {
            Ok(value) => value,
            Err(error) => return Err(KvCacheViewError::Store(error)),
        };
        let cache = match self.caches.get_mut(&id) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                    id,
                }));
            }
        };
        match cache.require_key_value() {
            Ok(()) => {}
            Err(error) => return Err(KvCacheViewError::Store(error)),
        }
        let (offset, _) = match cache.row_span(pending, 1) {
            Ok(value) => value,
            Err(error) => return Err(KvCacheViewError::Store(error)),
        };
        let index = cache.span.allocation_index;
        match cache.allocations.get_mut(index) {
            Some(owned) => Ok((&mut owned.allocation, offset)),
            None => Err(KvCacheViewError::Store(
                KvCacheStoreError::MissingAllocation { index },
            )),
        }
    }
}

fn rows_view<A: DeviceAllocation>(
    cache: &DeviceKvCache<A>,
    first_row: u64,
    rows: u64,
) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
    let (offset, length) = match cache.row_span(first_row, rows) {
        Ok(value) => value,
        Err(error) => return Err(KvCacheViewError::Store(error)),
    };
    let owned = match cache.allocations().get(cache.span.allocation_index) {
        Some(value) => value,
        None => {
            return Err(KvCacheViewError::Store(
                KvCacheStoreError::MissingAllocation {
                    index: cache.span.allocation_index,
                },
            ));
        }
    };
    match DeviceAllocationView::new(owned.allocation(), offset, length) {
        Ok(view) => Ok(view),
        Err(source) => Err(KvCacheViewError::View(source)),
    }
}
