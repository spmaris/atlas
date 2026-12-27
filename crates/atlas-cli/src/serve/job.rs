use std::time::Instant;

use atlas_core::TokenId;
use atlas_runtime::TokenSelection;
use tokio::sync::mpsc::UnboundedSender;

/// One generation for the model thread. Dropping the receiving end of
/// `events` cancels it.
pub struct Job {
    pub prompt: Vec<TokenId>,
    pub max_tokens: u64,
    pub selection: TokenSelection,
    pub stops: Vec<String>,
    /// The reply is read for tool calls, so their tags stay in its text.
    pub tools: bool,
    /// The reply starts inside a think block.
    pub thinking: bool,
    pub events: UnboundedSender<Event>,
    pub submitted: Instant,
}

#[derive(Debug)]
pub enum Event {
    Text(String),
    /// Text of a think block, in a reply that thinks or is read for tool calls.
    Reasoning(String),
    Done(Finish),
    Failed(String),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
}

impl FinishReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Finish {
    pub reason: FinishReason,
    pub prompt_tokens: u64,
    pub reused_prompt_tokens: u64,
    pub completion_tokens: u64,
    /// Time the job waited for the model thread.
    pub queue_ms: f64,
    /// From submission to the first generated token, queue wait included.
    pub ttft_ms: Option<f64>,
    /// Decode rate over the generated tokens after the first.
    pub tokens_per_second: Option<f64>,
    /// Every generated id in step order, the stop token included.
    pub token_ids: Vec<u64>,
}
