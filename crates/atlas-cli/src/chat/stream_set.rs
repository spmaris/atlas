use atlas_backend::ModelBackend;
use atlas_core::TokenId;
use atlas_runtime::{Qwen4Streams, Runtime, RuntimeError, StreamOutput, StreamToken};

/// A fixed number of sequences decoded together, one token of each per step.
pub trait StreamSet {
    fn slots(&self) -> usize;
    /// Most prompt rows one read takes.
    fn prompt_chunk(&self) -> usize;
    /// Returns `slot` to position zero for a new prompt.
    fn reset(&mut self, slot: usize) -> Result<(), RuntimeError>;
    /// Reads each slot's tokens after what it already holds, all in one prompt
    /// chunk; slots rise. After an error the named slots need a reset.
    fn read_prompts(&mut self, reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError>;
    /// Forwards one token per named slot; what each row wants comes back, in the order given.
    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError>;
    /// Releases the set and creates it again with every slot empty.
    fn rebuild(&mut self) -> Result<(), RuntimeError>;
}

/// The runtime's Qwen4 stream set.
pub struct RuntimeStreams<'r, B: ModelBackend> {
    runtime: &'r mut Runtime<B>,
    streams: Option<Qwen4Streams<B::Allocation>>,
    count: u64,
    rows: u64,
}

impl<'r, B: ModelBackend> RuntimeStreams<'r, B> {
    pub fn new(runtime: &'r mut Runtime<B>, count: u64, rows: u64) -> Result<Self, RuntimeError> {
        let streams = runtime.new_qwen4_streams(count, rows)?;
        Ok(Self {
            runtime,
            streams: Some(streams),
            count,
            rows,
        })
    }

    pub fn release(mut self) -> Result<(), RuntimeError> {
        match self.streams.take() {
            Some(streams) => self.runtime.release_qwen4_streams(streams),
            None => Ok(()),
        }
    }

    fn held(
        &mut self,
    ) -> Result<(&mut Runtime<B>, &mut Qwen4Streams<B::Allocation>), RuntimeError> {
        match self.streams.as_mut() {
            Some(streams) => Ok((&mut *self.runtime, streams)),
            None => Err(RuntimeError::ForwardContract),
        }
    }
}

impl<B: ModelBackend> StreamSet for RuntimeStreams<'_, B> {
    fn slots(&self) -> usize {
        usize::try_from(self.count).unwrap_or(usize::MAX)
    }

    fn prompt_chunk(&self) -> usize {
        usize::try_from(self.runtime.prompt_chunk()).unwrap_or(usize::MAX)
    }

    fn reset(&mut self, slot: usize) -> Result<(), RuntimeError> {
        let (runtime, streams) = self.held()?;
        runtime.reset_qwen4_stream(streams, slot)
    }

    fn read_prompts(&mut self, reads: &[(usize, &[TokenId])]) -> Result<(), RuntimeError> {
        let (runtime, streams) = self.held()?;
        runtime.read_qwen4_streams_prompts(streams, reads)
    }

    fn step(&mut self, tokens: &[StreamToken]) -> Result<Vec<StreamOutput>, RuntimeError> {
        let (runtime, streams) = self.held()?;
        runtime.run_qwen4_streams_rows(streams, tokens)
    }

    fn rebuild(&mut self) -> Result<(), RuntimeError> {
        if let Some(streams) = self.streams.take() {
            self.runtime.release_qwen4_streams(streams)?;
        }
        self.streams = Some(self.runtime.new_qwen4_streams(self.count, self.rows)?);
        Ok(())
    }
}
