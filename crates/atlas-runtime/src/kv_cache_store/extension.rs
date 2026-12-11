use super::*;

/// A cache's allocation and the byte ranges of its uncommitted rows.
pub(crate) type UncommittedSpans<'a, A> = (&'a mut A, Vec<(u64, u64)>);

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
        if self.extensions.contains_key(&id) {
            return Err(KvCacheStoreError::ExtensionInProgress { active: id });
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
        self.extensions.insert(id, extension);
        Ok(extension)
    }

    pub(super) fn active_extension(
        &self,
        id: KvCacheId,
    ) -> Result<KvCacheExtension, KvCacheStoreError> {
        match self.extensions.get(&id) {
            Some(active) => Ok(*active),
            None => Err(KvCacheStoreError::MissingExtension { id }),
        }
    }

    fn checked_commit(&mut self, id: KvCacheId) -> Result<u64, KvCacheStoreError> {
        let extension = match self.active_extension(id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_commit_extension) {
            return Err(KvCacheStoreError::MissingExtension { id });
        }
        let cache = match self.caches.get(&id) {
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
            Ok(_) => Ok(committed),
            Err(error) => Err(error),
        }
    }

    pub fn commit_extension(&mut self, id: KvCacheId) -> Result<u64, KvCacheStoreError> {
        let committed = match self.checked_commit(id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(cache) = self.caches.get_mut(&id) {
            cache.committed_rows = committed;
        }
        self.extensions.remove(&id);
        Ok(committed)
    }

    /// Every id is validated first (known, one outstanding append, listed once,
    /// the checks of `commit_extension`) without changing anything; only then
    /// are all row counts applied, which cannot fail. On an error every append
    /// is still outstanding for the caller to cancel.
    pub fn commit_extensions(&mut self, ids: &[KvCacheId]) -> Result<(), KvCacheStoreError> {
        let mut planned: Vec<(KvCacheId, u64)> = Vec::new();
        for id in ids {
            if planned.iter().any(|(seen, _)| seen == id) {
                return Err(KvCacheStoreError::DuplicateCommit { id: *id });
            }
            match self.checked_commit(*id) {
                Ok(committed) => planned.push((*id, committed)),
                Err(error) => return Err(error),
            }
        }
        for (id, committed) in planned {
            if let Some(cache) = self.caches.get_mut(&id) {
                cache.committed_rows = committed;
            }
            self.extensions.remove(&id);
        }
        Ok(())
    }

    /// Lowers the committed rows of a cache with no outstanding append to
    /// `rows`; the rows past it become free for the next appends.
    pub(crate) fn truncate_committed_rows(
        &mut self,
        id: KvCacheId,
        rows: u64,
    ) -> Result<(), KvCacheStoreError> {
        if self.extensions.contains_key(&id) {
            return Err(KvCacheStoreError::ExtensionInProgress { active: id });
        }
        match self.caches.get_mut(&id) {
            None => Err(KvCacheStoreError::UnknownCache { id }),
            Some(cache) if rows > cache.committed_rows => {
                Err(KvCacheStoreError::CommittedRowRangeExceeded {
                    id,
                    first_row: 0,
                    rows,
                    committed_rows: cache.committed_rows,
                })
            }
            Some(cache) => {
                cache.committed_rows = rows;
                Ok(())
            }
        }
    }

    /// The allocation of a cache and the byte ranges (offset, length) of every
    /// row at or past its committed rows, one per plane.
    pub(crate) fn uncommitted_spans(
        &mut self,
        id: KvCacheId,
    ) -> Result<UncommittedSpans<'_, A>, KvCacheStoreError> {
        let cache = match self.caches.get_mut(&id) {
            Some(value) => value,
            None => return Err(KvCacheStoreError::UnknownCache { id }),
        };
        let capacity = cache.geometry.sequence_capacity_rows;
        let free = capacity - cache.committed_rows;
        let mut spans = Vec::new();
        for plane in 0..cache.geometry.plane_count() {
            let first = plane * capacity + cache.committed_rows;
            spans.push(cache.row_span(first, free)?);
        }
        let index = cache.span.allocation_index;
        match cache.allocations.get_mut(index) {
            Some(owned) => Ok((&mut owned.allocation, spans)),
            None => Err(KvCacheStoreError::MissingAllocation { index }),
        }
    }

    pub fn cancel_extension(&mut self, id: KvCacheId) -> Result<(), KvCacheStoreError> {
        match self.active_extension(id) {
            Ok(_) => {
                self.extensions.remove(&id);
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
