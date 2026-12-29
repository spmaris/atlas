//! Plan-driven forward pass of the Qwen4 operation shapes (low-rank hyper
//! connections, gated delta-net and grouped attention mixers, n-gram
//! embeddings, fused-gate-up experts with a gated shared expert).

mod attention_rows;
mod attention_sequence;
mod draft;
mod draft_input;
mod draft_step;
mod draft_vocabulary;
mod embedding_read;
mod experts_device;
mod experts_draft;
mod experts_rows;
mod forward;
mod gather;
mod host_reservation;
mod host_rows;
mod indexer;
mod kernels;
mod lifecycle;
mod linear_group;
mod linear_mixed;
mod mark;
mod mixer;
mod moe;
mod moe_rows;
mod ngram;
mod ngram_rows;
mod packed;
mod parked;
mod parking;
mod prefetch;
mod read_store;
mod reads;
mod retained;
mod row;
mod row_buffers;
mod rows;
mod rows_calls;
mod rows_tail;
mod split;
mod split_tail;
mod state;
mod streams;
mod walk;

pub use draft::{Qwen4Hidden, draft_top1};
pub(crate) use draft_input::DraftNorms;
pub(crate) use draft_vocabulary::DraftVocabulary;
pub(crate) use host_reservation::HostRowsReservation;
pub(crate) use parking::{Cut, usable_cut};
pub(super) use read_store::ReadStore;
pub(super) use reads::Reads;
pub(crate) use retained::{Held, RetainedSequence};
pub(super) use row_buffers::NGRAM_CHUNK_ROWS;
pub use split::Qwen4Split;
pub use state::Qwen4State;
pub use streams::{Qwen4Streams, StreamOutput, StreamToken, StreamWants};

#[cfg(test)]
mod host_rows_tests;
#[cfg(test)]
mod parking_tests;
#[cfg(test)]
mod read_store_tests;
