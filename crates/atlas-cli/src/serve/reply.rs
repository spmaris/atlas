//! What a client gets of a generation: the deltas of a stream, and the message
//! they add up to. A request with tools has its reply read for calls; any
//! other reply is its text as it comes.

use atlas_tokenizer::{ReplyParser, ReplyPiece, ToolDefinition};
use serde_json::{Value, json};

use super::{
    job::{Finish, FinishReason},
    response::{self, Header},
};

/// The reading of one reply.
pub struct Reply {
    parser: Option<ReplyParser>,
    /// What the ids of this reply's calls start with.
    ids: String,
    calls: usize,
}

impl Reply {
    #[must_use]
    pub fn new(header: &Header, tools: &[ToolDefinition]) -> Self {
        let serial = header.id.trim_start_matches("chatcmpl-");
        Self {
            parser: (!tools.is_empty()).then(|| ReplyParser::new(tools)),
            ids: format!("call_{serial}"),
            calls: 0,
        }
    }

    #[must_use]
    pub fn reasoning(piece: String) -> Value {
        json!({"reasoning_content": piece})
    }

    /// The deltas `piece` completes; none while it may be part of a call.
    pub fn text(&mut self, piece: String) -> Vec<Value> {
        let Some(parser) = self.parser.as_mut() else {
            return vec![json!({"content": piece})];
        };
        let pieces = parser.push(&piece);
        self.deltas(pieces)
    }

    /// The last deltas; a reply with a call finishes for its calls.
    pub fn finish(&mut self, finish: &mut Finish) -> Vec<Value> {
        let pieces = self.parser.as_mut().map(ReplyParser::finish);
        let deltas = self.deltas(pieces.unwrap_or_default());
        if self.calls > 0 {
            finish.reason = FinishReason::ToolCalls;
        }
        deltas
    }

    fn deltas(&mut self, pieces: Vec<ReplyPiece>) -> Vec<Value> {
        let mut deltas = Vec::with_capacity(pieces.len());
        for piece in pieces {
            match piece {
                ReplyPiece::Text(text) => deltas.push(json!({"content": text})),
                ReplyPiece::Call { name, arguments } => {
                    let index = self.calls;
                    self.calls += 1;
                    deltas.push(json!({"tool_calls": [{
                        "index": index,
                        "id": format!("{}_{index}", self.ids),
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }]}));
                }
            }
        }
        deltas
    }
}

/// The message of a reply that is not streamed.
#[derive(Default)]
pub struct Message {
    content: String,
    reasoning: String,
    calls: Vec<Value>,
}

impl Message {
    pub fn add(&mut self, deltas: Vec<Value>) {
        for mut delta in deltas {
            if let Some(text) = delta["content"].as_str() {
                self.content.push_str(text);
            }
            if let Some(text) = delta["reasoning_content"].as_str() {
                self.reasoning.push_str(text);
            }
            if let Value::Array(calls) = delta["tool_calls"].take() {
                for mut call in calls {
                    if let Some(call) = call.as_object_mut() {
                        call.remove("index");
                    }
                    self.calls.push(call);
                }
            }
        }
    }

    #[must_use]
    pub fn completion(self, header: &Header, finish: &Finish) -> Value {
        let mut body = response::completion(header, &self.content, finish);
        let message = &mut body["choices"][0]["message"];
        if !self.reasoning.is_empty() {
            message["reasoning_content"] = Value::from(self.reasoning);
        }
        if !self.calls.is_empty() {
            message["tool_calls"] = Value::Array(self.calls);
            if self.content.is_empty() {
                message["content"] = Value::Null;
            }
        }
        body
    }
}
