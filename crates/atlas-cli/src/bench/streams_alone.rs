//! The check of `bench --streams`: each stream decoded alone must give the
//! tokens it gave in the batch.

use atlas_backend::ModelBackend;
use atlas_runtime::Runtime;

use super::{streams::Inputs, streams_run::decode};
use crate::error::CliError;

/// Where a stream's batched tokens leave its alone tokens; `None` marks a
/// run that ended before that index.
#[derive(Debug, PartialEq, Eq)]
pub struct Divergence {
    pub stream: usize,
    pub index: usize,
    pub batched: Option<u64>,
    pub alone: Option<u64>,
}

/// What the alone runs found: a verdict per stream, and the step latencies of
/// the first stream's run.
pub struct Alone {
    pub divergences: Vec<Option<Divergence>>,
    pub first_steps: Vec<(usize, f64)>,
}

pub fn first_divergence(stream: usize, batched: &[u64], alone: &[u64]) -> Option<Divergence> {
    let index = (0..batched.len().max(alone.len()))
        .find(|index| batched.get(*index) != alone.get(*index))?;
    Some(Divergence {
        stream,
        index,
        batched: batched.get(index).copied(),
        alone: alone.get(index).copied(),
    })
}

pub fn describe(divergence: &Divergence) -> String {
    let id = |id: Option<u64>| id.map_or_else(|| "none".to_owned(), |id| id.to_string());
    format!(
        "stream {}: diverged from alone run at generated token {}: batched {} alone {}",
        divergence.stream,
        divergence.index,
        id(divergence.batched),
        id(divergence.alone)
    )
}

/// Decodes the prompts one at a time, each in a state of its own released
/// before the next.
pub fn check<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    inputs: &Inputs<'_>,
    batched: &[Vec<u64>],
) -> Result<Alone, CliError> {
    let mut divergences = Vec::with_capacity(batched.len());
    let mut first_steps = Vec::new();
    for (slot, tokens) in batched.iter().enumerate() {
        let (alone, steps, _) = decode(runtime, inputs, &inputs.prompts[slot..=slot], &mut None)?;
        divergences.push(first_divergence(slot, tokens, &alone[0]));
        if slot == 0 {
            first_steps = steps;
        }
    }
    Ok(Alone {
        divergences,
        first_steps,
    })
}
