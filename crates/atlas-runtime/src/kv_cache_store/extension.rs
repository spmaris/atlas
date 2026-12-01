use super::*;

impl<A: DeviceAllocation> DeviceKvCache<A> {
    pub(super) fn row_span(
        &self,
        first_row: u64,
        rows: u64,
    ) -> Result<(u64, u64), KvCacheStoreError> {
        let row_bytes = match self.geometry.row_bytes() {
            Ok(value) => value,
            Err(source) => return Err(source),
        };
        let (relative, length) = match (
            first_row.checked_mul(row_bytes),
            rows.checked_mul(row_bytes),
        ) {
            (Some(relative), Some(length)) => (relative, length),
            _ => return Err(KvCacheStoreError::SpanOverflow),
        };
        let offset = match self.span.offset.checked_add(relative) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::SpanOverflow),
        };
        if !offset.is_multiple_of(ELEMENT_BYTES) {
            return Err(KvCacheStoreError::MisalignedOffset { offset });
        }
        let end = match offset.checked_add(length) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::SpanOverflow),
        };
        let owned = match self.allocations().get(self.span.allocation_index) {
            Some(value) => value,
            None => {
                return Err(KvCacheStoreError::MissingAllocation {
                    index: self.span.allocation_index,
                });
            }
        };
        let allocation_bytes = owned.allocation().byte_len();
        if end > allocation_bytes {
            return Err(KvCacheStoreError::SpanOutOfBounds {
                offset,
                length,
                allocation_bytes,
            });
        }
        Ok((offset, length))
    }
}

impl<A: DeviceAllocation> KvCacheStore<A> {
    pub fn begin_extension(
        &mut self,
        id: KvCacheId,
        rows: u64,
    ) -> Result<KvCacheExtension, KvCacheStoreError> {
        if rows == 0 {
            return Err(KvCacheStoreError::ZeroExtensionRows);
        }
        let cache = match self.caches.get(&id) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::UnknownCache { id }),
        };
        if let Some(active) = self.extension {
            return Err(KvCacheStoreError::ExtensionInProgress { active: active.id });
        }
        let capacity = cache.geometry.sequence_capacity_rows;
        match cache.committed_rows.checked_add(rows) {
            Some(end) if end <= capacity => {}
            _ => {
                return Err(KvCacheStoreError::SequenceCapacityExceeded {
                    id,
                    committed: cache.committed_rows,
                    requested: rows,
                    capacity,
                });
            }
        }
        match cache.row_span(cache.committed_rows, rows) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        let extension = KvCacheExtension {
            id,
            first_row: cache.committed_rows,
            rows,
        };
        self.extension = Some(extension);
        Ok(extension)
    }

    pub(super) fn active_extension(
        &self,
        id: KvCacheId,
    ) -> Result<KvCacheExtension, KvCacheStoreError> {
        match self.extension {
            Some(active) if active.id == id => Ok(active),
            Some(active) => Err(KvCacheStoreError::ExtensionMismatch {
                requested: id,
                active: active.id,
            }),
            None => Err(KvCacheStoreError::MissingExtension { id }),
        }
    }

    pub fn commit_extension(&mut self, id: KvCacheId) -> Result<u64, KvCacheStoreError> {
        let extension = match self.active_extension(id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_commit_extension) {
            return Err(KvCacheStoreError::MissingExtension { id });
        }
        let cache = match self.caches.get_mut(&id) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::UnknownCache { id }),
        };
        let capacity = cache.geometry.sequence_capacity_rows;
        let committed = match cache.committed_rows.checked_add(extension.rows) {
            Some(end) if end <= capacity && cache.committed_rows == extension.first_row => end,
            _ => {
                return Err(KvCacheStoreError::SequenceCapacityExceeded {
                    id,
                    committed: cache.committed_rows,
                    requested: extension.rows,
                    capacity,
                });
            }
        };
        match cache.row_span(extension.first_row, extension.rows) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        cache.committed_rows = committed;
        self.extension = None;
        Ok(committed)
    }

    pub fn cancel_extension(&mut self, id: KvCacheId) -> Result<(), KvCacheStoreError> {
        match self.active_extension(id) {
            Ok(_) => {
                self.extension = None;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    pub fn committed_rows_view(
        &self,
        id: KvCacheId,
    ) -> Result<KvCacheRowsView<'_, A>, KvCacheViewError> {
        let cache = match self.caches.get(&id) {
            Some(value) => value,
            None => {
                return Err(KvCacheViewError::Store(KvCacheStoreError::UnknownCache {
                    id,
                }));
            }
        };
        if cache.geometry.role == KvCacheRole::KeyAndValuePlanes {
            return Err(KvCacheViewError::Store(
                KvCacheStoreError::TwoPlaneRoleUnsupported { id },
            ));
        }
        let (offset, length) = match cache.row_span(0, cache.committed_rows) {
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
            Ok(view) => Ok(KvCacheRowsView {
                view,
                rows: cache.committed_rows,
            }),
            Err(source) => Err(KvCacheViewError::View(source)),
        }
    }

    pub fn extension_view_mut(
        &mut self,
        id: KvCacheId,
    ) -> Result<KvCacheExtensionViewMut<'_, A>, KvCacheViewError> {
        let extension = match self.active_extension(id) {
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
        if cache.geometry.role == KvCacheRole::KeyAndValuePlanes {
            return Err(KvCacheViewError::Store(
                KvCacheStoreError::TwoPlaneRoleUnsupported { id },
            ));
        }
        let (offset, length) = match cache.row_span(extension.first_row, extension.rows) {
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
            Ok(view) => Ok(KvCacheExtensionViewMut {
                view,
                first_row: extension.first_row,
                rows: extension.rows,
            }),
            Err(source) => Err(KvCacheViewError::View(source)),
        }
    }
}
