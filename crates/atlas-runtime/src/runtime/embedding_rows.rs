use std::collections::HashMap;
use std::sync::Mutex;

use atlas_core::TensorId;

/// The most rows the cache keeps before it is cleared.
pub(super) const CACHED_ROWS: usize = 16384;

/// A bounded host cache of embedding table rows keyed by table and token, so
/// a row read from the checkpoint once is not read again soon after. The
/// bytes are the checkpoint bytes.
pub(super) struct EmbeddingRowCache {
    rows: Mutex<HashMap<(TensorId, u64), Vec<u8>>>,
    bound: usize,
}

impl Default for EmbeddingRowCache {
    fn default() -> Self {
        Self::with_bound(CACHED_ROWS)
    }
}

impl EmbeddingRowCache {
    pub(super) fn with_bound(bound: usize) -> Self {
        Self {
            rows: Mutex::new(HashMap::new()),
            bound,
        }
    }

    /// The cached bytes of the row; a poisoned lock is a miss.
    pub(super) fn get(&self, tensor: TensorId, token: u64) -> Option<Vec<u8>> {
        match self.rows.lock() {
            Ok(rows) => rows.get(&(tensor, token)).cloned(),
            Err(_) => None,
        }
    }

    /// Remembers the row, clearing the cache first when it is full; a
    /// poisoned lock drops the row.
    pub(super) fn insert(&self, tensor: TensorId, token: u64, row: &[u8]) {
        if let Ok(mut rows) = self.rows.lock() {
            if !rows.contains_key(&(tensor, token)) && rows.len() >= self.bound {
                rows.clear();
            }
            rows.insert((tensor, token), row.to_vec());
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        match self.rows.lock() {
            Ok(rows) => rows.len(),
            Err(_) => 0,
        }
    }
}
