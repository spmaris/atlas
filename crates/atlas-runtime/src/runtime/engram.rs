//! Engram layers: table rows chosen by the last tokens are projected to one key
//! per residual stream and a value, which a gate adds to every stream.
//!
//! The rows depend on token ids only, so every read of a prompt chunk is queued
//! before its first operation runs. The tables themselves are never loaded.

use std::collections::BTreeMap;

use atlas_core::{ActivationId, EngramPlan, ModelPlan, TokenId};

use super::Runtime;
use super::qwen4::Reads;
use crate::{EngramError, RuntimeError};
use atlas_backend::DeviceMemoryBackend;

mod execution;
mod rows;
#[cfg(test)]
mod tests;

/// Decoded rows of consecutive positions, on the device as one activation.
struct UploadedRows {
    first: u64,
    count: u64,
    activation: ActivationId,
}

#[derive(Default)]
pub(super) struct EngramState {
    /// Indices of the plan's Engram operations; empty for every other model.
    operations: Vec<usize>,
    class_of_token: Option<Vec<u32>>,
    /// Class of every token since the start of the text.
    history: Vec<u32>,
    /// Reads in flight by operation and position. Bounded by the positions of
    /// one prompt chunk: `start_engram_reads` is the only producer.
    pending: BTreeMap<(usize, u64), Reads>,
    /// At most one batch per operation.
    uploaded: BTreeMap<usize, UploadedRows>,
    /// Uploads with rows of a text that was replaced, still to be released.
    stale: Vec<UploadedRows>,
}

impl EngramState {
    pub(super) fn new(plan: &ModelPlan) -> Self {
        let operations = plan.operations().iter().enumerate();
        Self {
            operations: operations
                .filter(|(_, operation)| operation.engram().is_some())
                .map(|(index, _)| index)
                .collect(),
            ..Self::default()
        }
    }

    fn class(&self, token: TokenId) -> Result<u32, EngramError> {
        let classes = match &self.class_of_token {
            Some(value) => value,
            None => return Err(EngramError::MissingTokenClasses),
        };
        let index = usize::try_from(token.value()).ok();
        match index.and_then(|index| classes.get(index)) {
            Some(class) => Ok(*class),
            None => Err(EngramError::UnknownToken {
                token: token.value(),
            }),
        }
    }

    /// Records `token` as the one at `position`; later tokens are forgotten
    /// unless it was already there.
    fn record(&mut self, position: u64, token: TokenId) -> Result<(), EngramError> {
        let class = match self.class(token) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let known = self.history.len();
        let at = match usize::try_from(position) {
            Ok(value) if value <= known => value,
            _ => {
                return Err(EngramError::MissingHistory {
                    position,
                    known: known as u64,
                });
            }
        };
        if self.history.get(at) != Some(&class) {
            self.history.truncate(at);
            self.history.push(class);
            self.pending.retain(|(_, pending), _| *pending < position);
            for operation in &self.operations {
                let behind = |rows: &UploadedRows| rows.first + rows.count > position;
                if self.uploaded.get(operation).is_some_and(behind) {
                    self.stale.extend(self.uploaded.remove(operation));
                }
            }
        }
        Ok(())
    }

    fn holds(&self, operation: usize, position: u64) -> bool {
        self.pending.contains_key(&(operation, position))
            || self.uploaded.get(&operation).is_some_and(|rows| {
                position
                    .checked_sub(rows.first)
                    .is_some_and(|at| at < rows.count)
            })
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Sets the class of every token id, which the Engram tables of the plan
    /// are hashed over. A plan without Engram layers ignores it.
    pub fn with_token_classes(mut self, class_of_token: Vec<u32>) -> Result<Self, RuntimeError> {
        for index in &self.engram.operations {
            let Some(plan) = self.engram_plan(*index) else {
                return Err(RuntimeError::ForwardContract);
            };
            let classes = plan.token_classes();
            if let Some(class) = class_of_token.iter().find(|class| **class >= classes) {
                return Err(RuntimeError::Engram(EngramError::ClassOutOfRange {
                    class: *class,
                    classes,
                }));
            }
        }
        self.engram.class_of_token = Some(class_of_token);
        Ok(self)
    }

    fn engram_plan(&self, operation: usize) -> Option<&EngramPlan> {
        self.plan.operations().get(operation)?.engram()
    }

    /// Makes `tokens` the text so far, for a run that starts behind tokens whose
    /// caches it reuses.
    pub(super) fn restart_engram_history(
        &mut self,
        tokens: &[TokenId],
    ) -> Result<(), RuntimeError> {
        if self.engram.operations.is_empty() {
            return Ok(());
        }
        match self.release_engram_rows() {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        self.engram.history.clear();
        for (position, token) in (0..).zip(tokens) {
            match self.engram.record(position, *token) {
                Ok(()) => {}
                Err(error) => return Err(RuntimeError::Engram(error)),
            }
        }
        Ok(())
    }

    /// Forgets every read in flight and releases the uploaded rows.
    pub(super) fn release_engram_rows(&mut self) -> Result<(), RuntimeError> {
        self.engram.pending.clear();
        let uploaded = std::mem::take(&mut self.engram.uploaded);
        self.engram.stale.extend(uploaded.into_values());
        self.release_stale_engram_rows()
    }

    /// Releases the uploads no position may read any more. The first failure is
    /// returned after everything was tried.
    fn release_stale_engram_rows(&mut self) -> Result<(), RuntimeError> {
        let mut result = Ok(());
        for rows in std::mem::take(&mut self.engram.stale) {
            match self.evict_activation(rows.activation) {
                Ok(_) => {}
                Err(error) if result.is_ok() => result = Err(error),
                Err(error) => tracing::error!(%error, "another Engram row release failed"),
            }
        }
        result
    }

    /// `release_engram_rows` after `primary` already failed.
    pub(super) fn release_engram_rows_after(&mut self, primary: RuntimeError) -> RuntimeError {
        match self.release_engram_rows() {
            Ok(()) => primary,
            Err(secondary) => RuntimeError::ForwardCleanup {
                primary: Box::new(primary),
                secondary: Box::new(secondary),
            },
        }
    }
}
