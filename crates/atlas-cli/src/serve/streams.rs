//! `serve --streams N`: up to N requests decoded together, one token of each per step.

use std::{
    sync::mpsc::{Receiver, TryRecvError},
    time::Instant,
};

use atlas_core::TokenId;
use atlas_runtime::{
    GenerationControl, GenerationStopReason, StreamOutput, StreamToken, StreamWants, TokenSampler,
    TokenSelection,
};
use atlas_tokenizer::Tokenizer;

use super::{
    job::Job,
    prompt_plan::{LARGE_CHUNK_ROWS, Reader, next_read},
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
    /// The lowest `turn` reads first.
    Reading {
        admitted: Admitted,
        read: usize,
        turn: u64,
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
    /// The last turn to read given out.
    turn: u64,
    /// The last request of the burst read first while no slot decodes.
    burst: u64,
    closed: bool,
}

/// Rows of one prompt after which the prompts waiting behind it read first, so
/// that a long prompt does not hold them until it is in.
const TURN_ROWS: usize = 2048;

/// Most prompt rows one read takes while a slot decodes: every decoding
/// stream waits for the read. Reads of 512 rows give 2 to 4 % more tokens per
/// second in all, but pauses of about 210 ms instead of 135.
const SHARED_READ_ROWS: usize = 256;

/// Most reads of prompts' short ends before one step. Such a read takes about
/// 40 ms however few its rows, so one per step holds back a burst of short
/// prompts, and two take no longer than one large read.
const SHORT_READS: usize = 2;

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
        turn: 0,
        burst: 0,
        closed: false,
    };
    loop {
        if let Err(source) = state.admit(inbox) {
            return state.recover(&format_error_chain(&CliError::Generation(source)));
        }
        if state.closed && state.slots.iter().all(|slot| matches!(slot, Slot::Free)) {
            return Ok(());
        }
        state.read();
        if let Err(source) = state.step() {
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
            self.turn += 1;
            self.slots[slot] = Slot::Reading {
                admitted,
                read: 0,
                turn: self.turn,
            };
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

    /// The prompt reads of one iteration: a large chunk, or up to `SHORT_READS`
    /// chunks of short ends. This bounds what the decoding slots wait.
    fn read(&mut self) {
        for short in 0..SHORT_READS {
            let planned = self.plan_read();
            let rows: usize = planned.iter().map(|(_, rows)| rows).sum();
            let large = rows >= LARGE_CHUNK_ROWS;
            if rows == 0 || (large && short > 0) {
                return;
            }
            self.read_chunk(planned);
            if large {
                return;
            }
        }
    }

    /// The `(slot, rows)` of the next chunk of the waiting prompts, first come
    /// first served. Frees the slots of cancelled requests; a slot with nothing
    /// left to read moves to decoding.
    fn plan_read(&mut self) -> Vec<(usize, usize)> {
        let mut readers = Vec::new();
        for slot in 0..self.slots.len() {
            let Slot::Reading {
                admitted,
                read,
                turn,
            } = &self.slots[slot]
            else {
                continue;
            };
            let total = admitted.job.prompt.len() - 1;
            if admitted.job.events.is_closed() {
                tracing::info!(trace = admitted.trace, generated = 0, "request cancelled");
                self.slots[slot] = Slot::Free;
            } else if *read == total {
                self.start_decoding(slot);
            } else {
                let read = *read;
                readers.push((admitted.trace, *turn, Reader { slot, read, total }));
            }
        }
        let decoding = |slot: &Slot<'_>| matches!(slot, Slot::Decoding(_));
        let decoding = self.slots.iter().any(decoding);
        // The first slot to decode ends the whole chunks. Until then the prompt
        // with the fewest rows in goes first, so that a burst of long prompts gets
        // its whole chunks before the first of them is in. Requests that come once
        // two prompts have begun wait behind them, or a steady stream of new ones
        // would hold back the first.
        if readers
            .iter()
            .filter(|(.., reader)| reader.read > 0)
            .count()
            < 2
        {
            self.burst = self.trace;
        }
        readers.sort_unstable_by_key(|(trace, turn, reader)| match decoding {
            true => (false, 0, *turn),
            false => (*trace > self.burst, reader.read, *turn),
        });
        let readers: Vec<Reader> = readers.into_iter().map(|(.., reader)| reader).collect();
        let chunk = self.set.prompt_chunk().max(1);
        let room = match decoding {
            true => SHARED_READ_ROWS.min(chunk),
            false => chunk,
        };
        next_read(&readers, room, chunk)
    }

    /// Reads one planned chunk; a slot whose prompt is in moves to decoding and
    /// joins this iteration's step.
    fn read_chunk(&mut self, planned: Vec<(usize, usize)>) {
        let reads: Vec<(usize, &[TokenId])> = planned
            .iter()
            .filter_map(|(slot, rows)| match &self.slots[*slot] {
                Slot::Reading { admitted, read, .. } => {
                    Some((*slot, &admitted.job.prompt[*read..*read + *rows]))
                }
                _ => None,
            })
            .collect();
        if reads.is_empty() {
            return;
        }
        let failed = match self.set.read_prompts(&reads) {
            Ok(()) => None,
            Err(source) => Some(format_error_chain(&CliError::Generation(source))),
        };
        for (slot, rows) in planned {
            let Slot::Reading {
                admitted,
                read,
                turn,
            } = &mut self.slots[slot]
            else {
                continue;
            };
            if let Some(chain) = &failed {
                fail(&admitted.job.events, admitted.trace, chain.clone());
                self.slots[slot] = Slot::Free;
                continue;
            }
            // A long prompt lets the ones that wait behind it go first now and then.
            if (*read + rows) / TURN_ROWS != *read / TURN_ROWS {
                self.turn += 1;
                *turn = self.turn;
            }
            *read += rows;
            if *read == admitted.job.prompt.len() - 1 {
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
        let sink = JobSink::new(&job.events, self.tokenizer, self.stop_token, stops)
            .reading(job.tools, job.thinking);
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

    /// One batched step over every decoding slot, then each one's token.
    fn step(&mut self) -> Result<(), atlas_runtime::RuntimeError> {
        let rows: Vec<StreamToken> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(slot, state)| match state {
                Slot::Decoding(running) => Some(StreamToken {
                    slot,
                    token: running.next,
                    wants: running.wants(),
                }),
                _ => None,
            })
            .collect();
        if rows.is_empty() {
            return Ok(());
        }
        let started = Instant::now();
        let outputs = self.set.step(&rows)?;
        let elapsed_ms = stats::nanoseconds_to_ms(started.elapsed().as_nanos());
        if outputs.len() != rows.len() {
            return Err(atlas_runtime::RuntimeError::ForwardContract);
        }
        for (StreamToken { slot, .. }, output) in rows.into_iter().zip(outputs) {
            if matches!(output, StreamOutput::Nothing) {
                return Err(atlas_runtime::RuntimeError::ForwardContract);
            }
            let Slot::Decoding(running) = &mut self.slots[slot] else {
                continue;
            };
            match running.accept(output, elapsed_ms, self.stop_token) {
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
    /// Only sampling needs the logits on the host.
    const fn wants(&self) -> StreamWants {
        match self.admitted.job.selection {
            TokenSelection::Greedy => StreamWants::Token,
            TokenSelection::Sample(_) => StreamWants::Logits,
        }
    }

    /// Takes or samples this step's token and hands it to the client; the reason the
    /// request ends, if it does.
    fn accept(
        &mut self,
        output: StreamOutput,
        elapsed_ms: f64,
        stop_token: u32,
    ) -> Result<Option<GenerationStopReason>, atlas_runtime::RuntimeError> {
        if !self.token_ids.is_empty() {
            self.decode_ms.push(elapsed_ms);
        }
        let token = match output {
            StreamOutput::Token(token) => token,
            StreamOutput::Logits(logits) => self.sampler.next_choice().select(&logits),
            StreamOutput::Nothing => Err(atlas_runtime::RuntimeError::ForwardContract),
        };
        let token = match token {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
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
