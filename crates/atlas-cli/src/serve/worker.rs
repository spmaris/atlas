use std::{
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread::{self, JoinHandle},
};

use atlas_core::{ExecutionTraceId, TokenId};
use atlas_runtime::{GenerationRequest, GenerationStopReason};
use atlas_tokenizer::Tokenizer;
use tokio::sync::mpsc::UnboundedSender;

use super::{
    job::{Event, Finish, FinishReason, Job},
    sink::{JobSink, SinkState},
    streams,
};
use crate::{
    bench::stats,
    chat::{session::GenerateFn, stream_set::StreamSet},
    error::CliError,
    error_reporting::format_error_chain,
};

/// What the model thread runs requests on: one generation at a time, or a
/// set of sequences decoded together.
pub enum Engine<'a, 'b> {
    Single(&'a mut GenerateFn<'b>),
    Streams(&'a mut (dyn StreamSet + 'b)),
}

/// The loop that runs jobs, handed the runtime's engine.
pub type JobLoop<'a> = dyn FnMut(Engine<'_, '_>) -> Result<(), CliError> + 'a;

/// Builds the runtime on the model thread and calls the job loop with it.
pub type Launch = Box<dyn FnOnce(&mut JobLoop<'_>) -> Result<(), CliError> + Send>;

pub struct Worker {
    pub jobs: SyncSender<Job>,
    pub thread: JoinHandle<()>,
}

/// Starts the model thread and waits until its runtime is built. A build
/// failure comes back as the error; `queue` jobs may wait behind the running ones.
pub fn spawn(
    queue: usize,
    tokenizer: Arc<Tokenizer>,
    stop_token: u32,
    launch: Launch,
) -> Result<Worker, CliError> {
    let (jobs, inbox) = sync_channel::<Job>(queue);
    let (ready, readiness) = sync_channel::<Result<(), CliError>>(1);
    let body = move || {
        let signal = ready.clone();
        let result = launch(&mut |engine| {
            let _ = signal.try_send(Ok(()));
            match engine {
                Engine::Single(generate) => {
                    serve_jobs(&inbox, generate, &tokenizer, stop_token);
                    Ok(())
                }
                Engine::Streams(set) => streams::serve(&inbox, set, &tokenizer, stop_token),
            }
        });
        if let Err(error) = result {
            let _ = ready.try_send(Err(error));
        }
    };
    let thread = match thread::Builder::new()
        .name("atlas-model".to_owned())
        .spawn(body)
    {
        Ok(value) => value,
        Err(source) => return Err(CliError::ServeThread(source)),
    };
    match readiness.recv() {
        Ok(Ok(())) => Ok(Worker { jobs, thread }),
        Ok(Err(error)) => {
            let _ = thread.join();
            Err(error)
        }
        Err(_) => {
            let _ = thread.join();
            Err(CliError::ServeWorkerStopped)
        }
    }
}

fn serve_jobs(
    inbox: &Receiver<Job>,
    generate: &mut GenerateFn<'_>,
    tokenizer: &Tokenizer,
    stop_token: u32,
) {
    let mut trace = 0_u64;
    while let Ok(job) = inbox.recv() {
        trace += 1;
        run_job(job, generate, tokenizer, stop_token, trace);
    }
}

/// What a finished generation produced, as the reply reports it.
pub struct Outcome {
    pub prompt_tokens: u64,
    pub reused_tokens: u64,
    pub completion_tokens: u64,
    pub stop_reason: GenerationStopReason,
    pub token_ids: Vec<u64>,
    /// Milliseconds of every decode step after the first.
    pub decode_ms: Vec<f64>,
}

/// Logs a request that failed and tells its client.
pub fn fail(events: &UnboundedSender<Event>, trace: u64, chain: String) {
    tracing::error!(trace, error_chain = %chain, "request generation failed");
    let _ = events.send(Event::Failed(chain));
}

/// Flushes the sink and sends the request's last event, unless its client left.
pub fn settle(job: &Job, mut sink: JobSink<'_>, outcome: Outcome, queue_ms: f64, trace: u64) {
    sink.flush();
    let reason = match &sink.state {
        SinkState::Cancelled => {
            tracing::info!(
                trace,
                generated = outcome.completion_tokens,
                "request cancelled"
            );
            return;
        }
        SinkState::Failed(message) => {
            let _ = job.events.send(Event::Failed(message.clone()));
            return;
        }
        SinkState::StopMatched => FinishReason::Stop,
        SinkState::Running => match outcome.stop_reason {
            GenerationStopReason::TokenLimit => FinishReason::Length,
            GenerationStopReason::StopToken | GenerationStopReason::Observer => FinishReason::Stop,
        },
    };
    let ttft_ms = sink
        .first_token
        .map(|at| stats::nanoseconds_to_ms(at.duration_since(job.submitted).as_nanos()));
    let finish = Finish {
        reason,
        prompt_tokens: outcome.prompt_tokens,
        reused_prompt_tokens: outcome.reused_tokens,
        completion_tokens: outcome.completion_tokens,
        queue_ms,
        ttft_ms,
        tokens_per_second: stats::tokens_per_second(&outcome.decode_ms),
        token_ids: outcome.token_ids,
    };
    let _ = job.events.send(Event::Done(finish));
}

fn run_job(
    mut job: Job,
    generate: &mut GenerateFn<'_>,
    tokenizer: &Tokenizer,
    stop_token: u32,
    trace: u64,
) {
    if job.events.is_closed() {
        tracing::info!(trace, "request left the queue before it ran");
        return;
    }
    let queue_ms = stats::nanoseconds_to_ms(job.submitted.elapsed().as_nanos());
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(trace),
        std::mem::take(&mut job.prompt),
        job.max_tokens,
    )
    .with_stop_token(TokenId::new(u64::from(stop_token)))
    .with_selection(job.selection);
    let stops = std::mem::take(&mut job.stops);
    let mut sink =
        JobSink::new(&job.events, tokenizer, stop_token, stops).reading(job.tools, job.thinking);
    let turn = match generate(request, &mut sink) {
        Ok(value) => value,
        Err(error) => return fail(&job.events, trace, format_error_chain(&error)),
    };
    let outcome = Outcome {
        prompt_tokens: turn.prompt_tokens,
        reused_tokens: turn.reused_tokens,
        completion_tokens: turn.generated_tokens,
        stop_reason: turn.stop_reason,
        token_ids: turn.steps.iter().map(|step| step.token).collect(),
        decode_ms: turn
            .steps
            .iter()
            .skip(1)
            .map(|step| stats::nanoseconds_to_ms(step.latency_nanoseconds))
            .collect(),
    };
    settle(&job, sink, outcome, queue_ms, trace);
}
