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

use super::{
    job::{Event, Finish, FinishReason, Job},
    sink::{JobSink, SinkState},
};
use crate::{
    bench::stats, chat::session::GenerateFn, error::CliError, error_reporting::format_error_chain,
};

/// The loop that runs jobs, handed the runtime's generate function.
pub type JobLoop<'a> = dyn FnMut(&mut GenerateFn<'_>) -> Result<(), CliError> + 'a;

/// Builds the runtime on the model thread and calls the job loop with it.
pub type Launch = Box<dyn FnOnce(&mut JobLoop<'_>) -> Result<(), CliError> + Send>;

pub struct Worker {
    pub jobs: SyncSender<Job>,
    pub thread: JoinHandle<()>,
}

/// Starts the model thread and waits until its runtime is built. A build
/// failure comes back as the error; `queue` jobs may wait behind the running one.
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
        let result = launch(&mut |generate| {
            let _ = signal.try_send(Ok(()));
            serve_jobs(&inbox, generate, &tokenizer, stop_token);
            Ok(())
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

fn run_job(
    job: Job,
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
    let request =
        GenerationRequest::from_prompt(ExecutionTraceId::new(trace), job.prompt, job.max_tokens)
            .with_stop_token(TokenId::new(u64::from(stop_token)))
            .with_selection(job.selection);
    let mut sink = JobSink::new(&job.events, tokenizer, stop_token, job.stops);
    let result = generate(request, &mut sink);
    let turn = match result {
        Ok(value) => value,
        Err(error) => {
            let chain = format_error_chain(&error);
            tracing::error!(trace, error_chain = %chain, "request generation failed");
            let _ = job.events.send(Event::Failed(chain));
            return;
        }
    };
    sink.flush();
    let reason = match &sink.state {
        SinkState::Cancelled => {
            tracing::info!(
                trace,
                generated = turn.generated_tokens,
                "request cancelled"
            );
            return;
        }
        SinkState::Failed(message) => {
            let _ = job.events.send(Event::Failed(message.clone()));
            return;
        }
        SinkState::StopMatched => FinishReason::Stop,
        SinkState::Running => match turn.stop_reason {
            GenerationStopReason::TokenLimit => FinishReason::Length,
            GenerationStopReason::StopToken | GenerationStopReason::Observer => FinishReason::Stop,
        },
    };
    let decode_latencies: Vec<f64> = turn
        .steps
        .iter()
        .skip(1)
        .map(|step| stats::nanoseconds_to_ms(step.latency_nanoseconds))
        .collect();
    let ttft_ms = sink
        .first_token
        .map(|at| stats::nanoseconds_to_ms(at.duration_since(job.submitted).as_nanos()));
    let finish = Finish {
        reason,
        prompt_tokens: turn.prompt_tokens,
        reused_prompt_tokens: turn.reused_tokens,
        completion_tokens: turn.generated_tokens,
        queue_ms,
        ttft_ms,
        tokens_per_second: stats::tokens_per_second(&decode_latencies),
        token_ids: turn.steps.iter().map(|step| step.token).collect(),
    };
    let _ = job.events.send(Event::Done(finish));
}
