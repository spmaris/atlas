//! `serve --streams N`: up to N requests decoded together, one token of each per step.

use std::{
    sync::mpsc::{Receiver, TryRecvError},
    time::Instant,
};

use atlas_core::TokenId;
use atlas_runtime::{
    GenerationControl, GenerationStopReason, PROMPT_CHUNK_ROWS, StreamToken, TokenSampler,
};
use atlas_tokenizer::Tokenizer;

use super::{
    job::Job,
    sink::JobSink,
    worker::{Outcome, fail, settle},
};
use crate::{
    bench::stats, chat::stream::TokenSink, chat::stream_set::StreamSet, error::CliError,
    error_reporting::format_error_chain,
};

/// A request admitted to a slot.
struct Admitted {
    job: Job,
    trace: u64,
    queue_ms: f64,
}

/// A request whose prompt is read and which now decodes.
struct Decoding<'t> {
    admitted: Admitted,
    sink: JobSink<'t>,
    sampler: TokenSampler,
    /// The token the next step reads.
    next: TokenId,
    token_ids: Vec<u64>,
    decode_ms: Vec<f64>,
}

enum Slot<'t> {
    Free,
    /// Reading the prompt but its last token; `read` of those are in the slot.
    Reading {
        admitted: Admitted,
        read: usize,
    },
    Decoding(Box<Decoding<'t>>),
}

impl Slot<'_> {
    fn events(&self) -> Option<&tokio::sync::mpsc::UnboundedSender<super::job::Event>> {
        match self {
            Self::Free => None,
            Self::Reading { admitted, .. } => Some(&admitted.job.events),
            Self::Decoding(running) => Some(&running.admitted.job.events),
        }
    }
}

struct Loop<'s, 't> {
    set: &'s mut dyn StreamSet,
    slots: Vec<Slot<'t>>,
    tokenizer: &'t Tokenizer,
    stop_token: u32,
    trace: u64,
    closed: bool,
}

/// While a slot decodes, reading slots join the batched step, one prompt token
/// each, once they outnumber `base + per_decoder * decoding`. Joining shortens
/// the pause between decoded tokens but delays the first token of the prompts.
pub(super) const MEASURED_JOIN: (usize, usize) = (11, 2);

/// Tests join whenever two slots are active, so small fixtures take the path.
const JOIN: (usize, usize) = if cfg!(test) { (0, 0) } else { MEASURED_JOIN };

/// Whether this iteration's reading slots join the batched step.
pub(super) fn joins(readers: usize, decoding: usize, (base, per_decoder): (usize, usize)) -> bool {
    decoding > 0 && readers + decoding >= 2 && readers >= base + per_decoder * decoding
}

/// Most prompt rows one read takes while a slot decodes: every decoding
/// stream waits for the read.
pub(super) const SHARED_PROMPT_CHUNK_ROWS: u64 = 16;

/// Prompt rows one read takes, given the runtime's prompt `chunk`.
pub(super) fn read_rows(decoding: bool, chunk: u64) -> usize {
    let rows = match decoding {
        true => SHARED_PROMPT_CHUNK_ROWS.min(chunk),
        false => chunk,
    };
    usize::try_from(rows).unwrap_or(1).max(1)
}

/// Runs requests from `inbox` in the set's slots until the inbox closes and
/// every slot is free. Only a set that cannot be recreated ends it early.
pub fn serve(
    inbox: &Receiver<Job>,
    set: &mut dyn StreamSet,
    tokenizer: &Tokenizer,
    stop_token: u32,
) -> Result<(), CliError> {
    let slots = (0..set.slots()).map(|_| Slot::Free).collect();
    let mut state = Loop {
        set,
        slots,
        tokenizer,
        stop_token,
        trace: 0,
        closed: false,
    };
    loop {
        if let Err(source) = state.admit(inbox) {
            return state.recover(&format_error_chain(&CliError::Generation(source)));
        }
        if state.closed && state.slots.iter().all(|slot| matches!(slot, Slot::Free)) {
            return Ok(());
        }
        let (mut readers, mut decoding) = (0, 0);
        for slot in &state.slots {
            match slot {
                Slot::Reading { .. } => readers += 1,
                Slot::Decoding(_) => decoding += 1,
                Slot::Free => {}
            }
        }
        let join = joins(readers, decoding, JOIN);
        match join {
            true => state.settle_readers(),
            false => state.read(),
        }
        if let Err(source) = state.step(join) {
            state.recover(&format_error_chain(&CliError::Generation(source)))?;
        }
    }
}

impl<'t> Loop<'_, 't> {
    /// The next request for a free slot: waits when nothing runs, else takes
    /// only what is already queued.
    fn take(&mut self, inbox: &Receiver<Job>) -> Option<Job> {
        if self.closed {
            return None;
        }
        let idle = self.slots.iter().all(|slot| matches!(slot, Slot::Free));
        let job = if idle {
            inbox.recv().ok()
        } else {
            match inbox.try_recv() {
                Ok(job) => Some(job),
                Err(TryRecvError::Empty) => return None,
                Err(TryRecvError::Disconnected) => None,
            }
        };
        if job.is_none() {
            self.closed = true;
        }
        job
    }

    /// Fills free slots, in order, with queued requests whose clients are still there.
    fn admit(&mut self, inbox: &Receiver<Job>) -> Result<(), atlas_runtime::RuntimeError> {
        for slot in 0..self.slots.len() {
            if !matches!(self.slots[slot], Slot::Free) {
                continue;
            }
            let admitted = loop {
                let Some(job) = self.take(inbox) else {
                    return Ok(());
                };
                self.trace += 1;
                let trace = self.trace;
                if job.events.is_closed() {
                    tracing::info!(trace, "request left the queue before it ran");
                    continue;
                }
                let queue_ms = stats::nanoseconds_to_ms(job.submitted.elapsed().as_nanos());
                let admitted = Admitted {
                    job,
                    trace,
                    queue_ms,
                };
                if admitted.job.prompt.is_empty() || admitted.job.max_tokens == 0 {
                    self.finish_unstarted(admitted);
                    continue;
                }
                break admitted;
            };
            self.slots[slot] = Slot::Reading { admitted, read: 0 };
            self.set.reset(slot)?;
        }
        Ok(())
    }

    /// A request with nothing to decode: an empty prompt fails, no reply tokens ends at once.
    fn finish_unstarted(&self, mut admitted: Admitted) {
        let job = &mut admitted.job;
        if job.prompt.is_empty() {
            return fail(
                &job.events,
                admitted.trace,
                "the prompt is empty".to_owned(),
            );
        }
        let stops = std::mem::take(&mut job.stops);
        let sink = JobSink::new(&job.events, self.tokenizer, self.stop_token, stops);
        let outcome = Outcome {
            prompt_tokens: u64::try_from(job.prompt.len()).unwrap_or(u64::MAX),
            reused_tokens: 0,
            completion_tokens: 0,
            stop_reason: GenerationStopReason::TokenLimit,
            token_ids: Vec::new(),
            decode_ms: Vec::new(),
        };
        settle(job, sink, outcome, admitted.queue_ms, admitted.trace);
    }

    /// Reads at most one prompt chunk into each reading slot; a slot whose
    /// prompt is in moves to decoding and joins this iteration's step.
    fn read(&mut self) {
        for slot in 0..self.slots.len() {
            // Per slot: a prompt that finished earlier in this pass now decodes.
            let decoding = self
                .slots
                .iter()
                .any(|state| matches!(state, Slot::Decoding(_)));
            let chunk = read_rows(decoding, PROMPT_CHUNK_ROWS);
            let Slot::Reading { admitted, read } = &mut self.slots[slot] else {
                continue;
            };
            let trace = admitted.trace;
            if admitted.job.events.is_closed() {
                tracing::info!(trace, generated = 0, "request cancelled");
                self.slots[slot] = Slot::Free;
                continue;
            }
            let earlier = admitted.job.prompt.len() - 1;
            let end = (*read + chunk).min(earlier);
            if end > *read {
                let rows = &admitted.job.prompt[*read..end];
                if let Err(source) = self.set.read_prompt(slot, rows) {
                    let chain = format_error_chain(&CliError::Generation(source));
                    fail(&admitted.job.events, trace, chain);
                    self.slots[slot] = Slot::Free;
                    continue;
                }
                *read = end;
            }
            if *read == earlier {
                self.start_decoding(slot);
            }
        }
    }

    /// With prompts reading inside the batched step: frees cancelled readers
    /// and moves those at their last prompt token to decoding.
    fn settle_readers(&mut self) {
        for slot in 0..self.slots.len() {
            let Slot::Reading { admitted, read } = &self.slots[slot] else {
                continue;
            };
            if admitted.job.events.is_closed() {
                tracing::info!(trace = admitted.trace, generated = 0, "request cancelled");
                self.slots[slot] = Slot::Free;
            } else if *read == admitted.job.prompt.len() - 1 {
                self.start_decoding(slot);
            }
        }
    }

    /// Moves a reading slot whose prompt but its last token is in to decoding.
    fn start_decoding(&mut self, slot: usize) {
        let Slot::Reading { mut admitted, .. } =
            std::mem::replace(&mut self.slots[slot], Slot::Free)
        else {
            return;
        };
        let job = &mut admitted.job;
        let stops = std::mem::take(&mut job.stops);
        let sink = JobSink::new(&job.events, self.tokenizer, self.stop_token, stops);
        let next = job.prompt[job.prompt.len() - 1];
        let sampler = TokenSampler::new(job.selection);
        self.slots[slot] = Slot::Decoding(Box::new(Decoding {
            admitted,
            sink,
            sampler,
            next,
            token_ids: Vec::new(),
            decode_ms: Vec::new(),
        }));
    }

    /// One batched step over every decoding slot, then each one's token; with
    /// `join`, every reading slot also adds its next prompt token.
    fn step(&mut self, join: bool) -> Result<(), atlas_runtime::RuntimeError> {
        let rows: Vec<StreamToken> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, state)| match state {
                Slot::Decoding(running) => Some(StreamToken {
                    slot,
                    token: running.next,
                    logits: true,
                }),
                Slot::Reading { admitted, read } if join => Some(StreamToken {
                    slot,
                    token: admitted.job.prompt[*read],
                    logits: false,
                }),
                _ => None,
            })
            .collect();
        if rows.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let logits = self.set.step(&rows)?;
        let elapsed_ms = stats::nanoseconds_to_ms(started.elapsed().as_nanos());
        if logits.len() != rows.len() {
            return Err(atlas_runtime::RuntimeError::ForwardContract);
        }
        for (StreamToken { slot, .. }, logits) in rows.into_iter().zip(logits) {
            if let Slot::Reading { read, .. } = &mut self.slots[slot] {
                *read += 1;
                continue;
            }
            let Some(logits) = logits else {
                return Err(atlas_runtime::RuntimeError::ForwardContract);
            };
            let Slot::Decoding(running) = &mut self.slots[slot] else {
                continue;
            };
            match running.accept(&logits, elapsed_ms, self.stop_token) {
                Ok(None) => {}
                Ok(Some(reason)) => {
                    if let Slot::Decoding(running) =
                        std::mem::replace(&mut self.slots[slot], Slot::Free)
                    {
                        running.finish(reason);
                    }
                }
                Err(source) => {
                    let chain = format_error_chain(&CliError::Generation(source));
                    fail(&running.admitted.job.events, running.admitted.trace, chain);
                    self.slots[slot] = Slot::Free;
                }
            }
        }
        Ok(())
    }

    /// After a failed step or reset every running request fails and the set
    /// is made anew; when that fails too, the loop ends.
    fn recover(&mut self, chain: &str) -> Result<(), CliError> {
        tracing::error!(error_chain = %chain, "batched step failed; failing every running request");
        for slot in &mut self.slots {
            if let Some(events) = slot.events() {
                let _ = events.send(super::job::Event::Failed(chain.to_owned()));
            }
            *slot = Slot::Free;
        }
        match self.set.rebuild() {
            Ok(()) => Ok(()),
            Err(source) => {
                let error = CliError::Generation(source);
                tracing::error!(error_chain = %format_error_chain(&error), "stream set could not be recreated");
                Err(error)
            }
        }
    }
}

impl Decoding<'_> {
    /// Samples this step's token and hands it to the client; the reason the
    /// request ends, if it does.
    fn accept(
        &mut self,
        logits: &[f32],
        elapsed_ms: f64,
        stop_token: u32,
    ) -> Result<Option<GenerationStopReason>, atlas_runtime::RuntimeError> {
        if !self.token_ids.is_empty() {
            self.decode_ms.push(elapsed_ms);
        }
        let token = self.sampler.next_choice().select(logits)?;
        let value = token.value();
        self.token_ids.push(value);
        let control = self.sink.accept(value);
        if value == u64::from(stop_token) {
            return Ok(Some(GenerationStopReason::StopToken));
        }
        if control == GenerationControl::Stop {
            return Ok(Some(GenerationStopReason::Observer));
        }
        let produced = u64::try_from(self.token_ids.len()).unwrap_or(u64::MAX);
        if produced >= self.admitted.job.max_tokens {
            return Ok(Some(GenerationStopReason::TokenLimit));
        }
        self.next = token;
        Ok(None)
    }

    fn finish(self, stop_reason: GenerationStopReason) {
        let Self {
            admitted,
            sink,
            token_ids,
            decode_ms,
            ..
        } = self;
        let outcome = Outcome {
            prompt_tokens: u64::try_from(admitted.job.prompt.len()).unwrap_or(u64::MAX),
            reused_tokens: 0,
            completion_tokens: u64::try_from(token_ids.len()).unwrap_or(u64::MAX),
            stop_reason,
            token_ids,
            decode_ms,
        };
        settle(
            &admitted.job,
            sink,
            outcome,
            admitted.queue_ms,
            admitted.trace,
        );
    }
}
