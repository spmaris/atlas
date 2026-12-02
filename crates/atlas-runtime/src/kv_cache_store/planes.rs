//! Two-plane layout: the key plane's rows come first in the span, then the
//! value plane's rows. Public views stay committed-only; the crate-internal
//! pending-row access lets the extending operation read and write its own row.

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum KvPlane {
    Key,
    Value,
}

impl KvCacheGeometry {
    pub(super) const fn plane_count(self) -> u64 {
        match self.role {
            KvCacheRole::KeyAndValuePlanes => 2,
            KvCacheRole::Key | KvCacheRole::Value | KvCacheRole::KeyValue => 1,
        }
    }

    pub fn total_bytes(self) -> Result<u64, KvCacheStoreError> {
        let row_bytes = match self.row_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match row_bytes
            .checked_mul(self.sequence_capacity_rows)
            .and_then(|plane| plane.checked_mul(self.plane_count()))
        {
            Some(value) => Ok(value),
            None => Err(KvCacheStoreError::GeometryOverflow),
        }
    }
}

impl<A: DeviceAllocation> DeviceKvCache<A> {
    fn plane_span(
        &self,
        plane: KvPlane,
        first_row: u64,
        rows: u64,
    ) -> Result<(u64, u64), KvCacheStoreError> {
        if self.geometry.role != KvCacheRole::KeyAndValuePlanes {
            return Err(KvCacheStoreError::TwoPlaneRoleRequired { id: self.id });
        }
        let first = match plane {
            KvPlane::Key => Some(first_row),
            KvPlane::Value => first_row.checked_add(self.geometry.sequence_capacity_rows),
        };
        match first {
            Some(first) => self.row_span(first, rows),
            None => Err(KvCacheStoreError::SpanOverflow),
        }
    }
}

impl<A: DeviceAllocation> KvCacheStore<A> {
    fn plane_view(
        &self,
        id: KvCacheId,
        plane: KvPlane,
        rows: u64,
    ) -> Result<KvCacheRowsView<'_, A>, KvCacheViewError> {
        self.plane_range_view(id, plane, 0, rows)
    }

    fn plane_range_view(
        &self,
        id: KvCacheId,
        plane: KvPlane,
        first_row: u64,
        rows: u64,
    ) -> Result<KvCacheRowsView<'_, A>, KvCacheViewError> {
        let cache = match self.caches.get(&id) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                    id,
                }));
            }
        };
        let (offset, length) = match cache.plane_span(plane, first_row, rows) {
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
            Ok(view) => Ok(KvCacheRowsView { view, rows }),
            Err(source) => Err(KvCacheViewError::View(source)),
        }
    }

    fn committed_rows_of(&self, id: KvCacheId) -> Result<u64, KvCacheViewError> {
        match self.caches.get(&id) {
            Some(cache) => Ok(cache.committed_rows),
            None => Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                id,
            })),
        }
    }

    pub fn committed_key_rows_view(
        &self,
        id: KvCacheId,
    ) -> Result<KvCacheRowsView<'_, A>, KvCacheViewError> {
        match self.committed_rows_of(id) {
            Ok(rows) => self.plane_view(id, KvPlane::Key, rows),
            Err(error) => Err(error),
        }
    }

    pub fn committed_value_rows_view(
        &self,
        id: KvCacheId,
    ) -> Result<KvCacheRowsView<'_, A>, KvCacheViewError> {
        match self.committed_rows_of(id) {
            Ok(rows) => self.plane_view(id, KvPlane::Value, rows),
            Err(error) => Err(error),
        }
    }

    pub(super) fn pending_row(&self, id: KvCacheId) -> Result<u64, KvCacheStoreError> {
        let extension = match self.active_extension(id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if extension.rows != 1 {
            return Err(KvCacheStoreError::PendingRowCount {
                id,
                rows: extension.rows,
            });
        }
        Ok(extension.first_row)
    }

    pub(crate) fn pending_plane_rows_view(
        &self,
        id: KvCacheId,
        plane: KvPlane,
    ) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
        let first = match self.pending_row(id) {
            Ok(value) => value,
            Err(error) => return Err(KvCacheViewError::Store(error)),
        };
        let rows = match first.checked_add(1) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(
                    KvCacheStoreError::AccountingOverflow,
                ));
            }
        };
        match self.plane_view(id, plane, rows) {
            Ok(rows) => Ok(rows.into_view()),
            Err(error) => Err(error),
        }
    }

    /// Committed rows `[first_row, first_row + rows)` of one plane, for a
    /// reader that needs an earlier group's rows (never the pending row).
    #[allow(
        dead_code,
        reason = "the overlapped pool reads the previous group's rows through it; only tests call it until then"
    )]
    pub(crate) fn committed_plane_range_view(
        &self,
        id: KvCacheId,
        plane: KvPlane,
        first_row: u64,
        rows: u64,
    ) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
        let committed_rows = match self.committed_rows_of(id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        match first_row.checked_add(rows) {
            Some(end) if end <= committed_rows => {}
            _ => {
                return Err(KvCacheViewError::Store(
                    KvCacheStoreError::CommittedRowRangeExceeded {
                        id,
                        first_row,
                        rows,
                        committed_rows,
                    },
                ));
            }
        }
        match self.plane_range_view(id, plane, first_row, rows) {
            Ok(view) => Ok(view.into_view()),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn pending_plane_range_view(
        &self,
        id: KvCacheId,
        plane: KvPlane,
        first_row: u64,
    ) -> Result<DeviceAllocationView<'_, A>, KvCacheViewError> {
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
        match self.plane_range_view(id, plane, first_row, rows) {
            Ok(rows) => Ok(rows.into_view()),
            Err(error) => Err(error),
        }
    }

    pub(crate) fn pending_row_view_mut(
        &mut self,
        id: KvCacheId,
        plane: KvPlane,
    ) -> Result<DeviceAllocationViewMut<'_, A>, KvCacheViewError> {
        let first = match self.pending_row(id) {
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
        let (offset, length) = match cache.plane_span(plane, first, 1) {
            Ok(value) => value,
            Err(error) => return Err(KvCacheViewError::Store(error)),
        };
        let index = cache.span.allocation_index;
        let owned = match cache.allocations.get_mut(index) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(
                    KvCacheStoreError::MissingAllocation { index },
                ));
            }
        };
        match DeviceAllocationViewMut::new(&mut owned.allocation, offset, length) {
            Ok(view) => Ok(view),
            Err(source) => Err(KvCacheViewError::View(source)),
        }
    }

    #[cfg(test)]
    pub(crate) fn fail_next_commit_extension_for_test(&mut self) {
        self.fail_next_commit_extension = true;
    }
}
