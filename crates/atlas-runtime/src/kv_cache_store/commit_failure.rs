use super::*;

pub struct KvCacheCommitFailure<A> {
    pub(super) error: KvCacheStoreError,
    pub(super) staged: StagedKvCache<A>,
}

impl<A> std::fmt::Debug for KvCacheCommitFailure<A> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("KvCacheCommitFailure")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<A> KvCacheCommitFailure<A> {
    #[must_use]
    pub const fn error(&self) -> &KvCacheStoreError {
        &self.error
    }

    #[must_use]
    pub const fn staged(&self) -> &StagedKvCache<A> {
        &self.staged
    }

    #[must_use]
    pub fn into_parts(self) -> (KvCacheStoreError, StagedKvCache<A>) {
        (self.error, self.staged)
    }
}
