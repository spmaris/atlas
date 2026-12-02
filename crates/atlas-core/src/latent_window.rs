use crate::{AttentionCompression, LatentSinkAttentionPlan};

impl LatentSinkAttentionPlan {
    #[must_use]
    pub const fn is_window_only(self) -> bool {
        matches!(self.compression(), AttentionCompression::None)
    }
}
