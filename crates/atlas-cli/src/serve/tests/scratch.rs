//! A prompt the backend has no working copy for: the client is told why.

use atlas_backend::{BackendError, DeviceMemoryOperation, NumericalExecutionOperation};
use atlas_core::TokenId;
use atlas_runtime::{GenerationError, GenerationRequest, RuntimeError, StreamOutput, StreamToken};

use super::support::{TestServer, chat, fake_service, post};
use crate::{
    chat::{
        session::{GenerateFn, TurnStats},
        stream::TokenSink,
        stream_set::StreamSet,
    },
    error::CliError,
    serve::worker::{Engine, JobLoop, Launch},
};

const TEXT: &str = "the card had no memory for this prompt: the working copy of the prompt \
                    attention needs 123456 bytes";

/// The failure as a generation reports it.
fn refused() -> RuntimeError {
    let source = BackendError::PromptAttentionCopy {
        byte_len: 123_456,
        operation: DeviceMemoryOperation::Allocate,
        source: Box::new(BackendError::ZeroByteDeviceAllocation),
    };
    RuntimeError::Generation(Box::new(GenerationError::StepFailed {
        completed_steps: 0,
        position: 0,
        primary: Box::new(RuntimeError::AttentionBackend {
            operation: 0,
            phase: NumericalExecutionOperation::Execute,
            source,
        }),
        cleanup: None,
        additional_cleanup_failures: 0,
    }))
}

/// A set that has no working copy for any prompt.
struct Refusing;

impl StreamSet for Refusing {
    fn slots(&self) -> usize {
        2
    }

    fn prompt_chunk(&self) -> usize {
        512
    }

    fn reset(&mut self, _slot: usize) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn read_prompts(&mut self, _reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        Err(refused())
    }

    fn step(&mut self, _tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        Err(RuntimeError::ForwardContract)
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        Ok(())
    }
}

fn check(launch: impl FnOnce() -> Launch + Send + 'static) {
    let server = TestServer::start(move || fake_service(4, launch()));
    let plain = post(server.address, &chat("one", 4, false));
    assert_eq!(plain.status, 500, "{}", plain.body);
    let message = plain.json()["error"]["message"].clone();
    assert!(
        message.as_str().is_some_and(|text| text.contains(TEXT)),
        "{message}"
    );
    // A stream has begun when the prompt is read, so its error is an event.
    let streamed = post(server.address, &chat("two", 4, true));
    assert_eq!(streamed.status, 200, "{}", streamed.body);
    let events = streamed.events();
    assert!(
        events.iter().any(|event| event.contains(TEXT)),
        "{events:?}"
    );
}

#[test]
fn a_missing_working_copy_is_named_in_plain_and_streamed_answers() {
    check(|| {
        Box::new(move |jobs: &mut JobLoop<'_>| {
            let mut generate =
                |_: GenerationRequest, _: &mut dyn TokenSink| -> Result<TurnStats, CliError> {
                    Err(CliError::Generation(refused()))
                };
            let generate: &mut GenerateFn<'_> = &mut generate;
            jobs(Engine::Single(generate))
        })
    });
}

#[test]
fn a_missing_working_copy_is_named_for_a_stream_set_too() {
    check(|| {
        Box::new(move |jobs: &mut JobLoop<'_>| {
            let mut set = Refusing;
            jobs(Engine::Streams(&mut set))
        })
    });
}
