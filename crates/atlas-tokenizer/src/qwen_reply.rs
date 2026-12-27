//! The calls in a Qwen4 reply, read as it arrives. The grammar and the typing
//! of values follow `Qwen4Detector` in the checkpoint's `qwen4_detector.py`:
//!
//! ```text
//! <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
//! ```
//!
//! No text is lost: what does not turn out to be a call is returned as text,
//! an unfinished call included, and so is text that follows a call. Only
//! whitespace between and after calls is dropped.

use serde_json::Value;

use crate::{
    chat_ml::TOOL_CALL_START_TOKEN as OPEN,
    ordered_json::{Members, OrderedJson},
    tools::ToolDefinition,
};

const PARAMETER_START: &str = "<parameter=";
const PARAMETER_END: &str = "\n</parameter>";
/// What ends a function's name.
const NAME_END: [&str; 2] = [">\n", ">\r\n"];
/// What ends a call.
const BLOCK_END: [&str; 2] = ["</function>\n</tool_call>", "</function>\r\n</tool_call>"];
/// Integers of a smaller size pass through a float unchanged.
const EXACT_FLOAT: f64 = 9_007_199_254_740_992.0;
/// What may follow [`OPEN`] in a call.
const HEADERS: [&str; 2] = ["\n<function=", "\r\n<function="];

/// A part of a reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReplyPiece {
    Text(String),
    /// A complete call; `arguments` is the text of a JSON object.
    Call {
        name: String,
        arguments: String,
    },
}

/// Reads one reply. Text is held back only while it could be part of a call.
#[derive(Debug)]
pub struct ReplyParser {
    /// Each declared function's name and parameter schemas.
    functions: Vec<(String, Value)>,
    pending: String,
    /// Whitespace after a call, dropped unless text follows it.
    space: String,
    called: bool,
    scan: Scan,
    /// Bytes of `pending` searched so far, over the whole reply.
    #[cfg(test)]
    scanned: usize,
}

/// How far the block at the start of the pending text has been searched, so
/// that no text is searched again as more arrives.
#[derive(Clone, Copy, Debug, Default)]
struct Scan {
    /// The end of the function's name and the start of the body, once found.
    name: Option<(usize, usize)>,
    /// Nothing sought next starts before this.
    from: usize,
}

/// What the text starting at [`OPEN`] turned out to be.
enum Block {
    Incomplete,
    /// Not a call; this many bytes are text.
    Text(usize),
    Call(ReplyPiece, usize),
}

impl ReplyParser {
    pub fn new(tools: &[ToolDefinition]) -> Self {
        let function = |tool: &ToolDefinition| {
            let declaration: Value = serde_json::from_str(tool.declaration()).ok()?;
            if declaration.get("type")? != "function" {
                return None;
            }
            let function = declaration.get("function")?;
            let name = function.get("name")?.as_str()?.to_owned();
            let parameters = function.get("parameters");
            let properties = parameters.and_then(|value| value.get("properties"));
            Some((name, properties.cloned().unwrap_or(Value::Null)))
        };
        Self {
            functions: tools.iter().filter_map(function).collect(),
            pending: String::new(),
            space: String::new(),
            called: false,
            scan: Scan::default(),
            #[cfg(test)]
            scanned: 0,
        }
    }

    /// The pieces that `text` completes.
    pub fn push(&mut self, text: &str) -> Vec<ReplyPiece> {
        self.pending.push_str(text);
        let mut pieces = Vec::new();
        loop {
            let found = self.pending.find(OPEN);
            #[cfg(test)]
            {
                self.scanned += found.map_or(self.pending.len(), |at| at + OPEN.len());
            }
            let Some(at) = found else {
                let kept = partial_open(&self.pending);
                let ready = self.pending.len() - kept;
                self.emit_text(ready, &mut pieces);
                return pieces;
            };
            self.emit_text(at, &mut pieces);
            let block = self.block();
            if !matches!(block, Block::Incomplete) {
                self.scan = Scan::default();
            }
            match block {
                Block::Incomplete => return pieces,
                Block::Text(length) => self.emit_text(length, &mut pieces),
                Block::Call(call, length) => {
                    self.pending.drain(..length);
                    self.space.clear();
                    self.called = true;
                    pieces.push(call);
                }
            }
        }
    }

    /// What is still held once the reply has ended: an unfinished call or tag,
    /// as text.
    pub fn finish(&mut self) -> Vec<ReplyPiece> {
        let space = std::mem::take(&mut self.space);
        self.scan = Scan::default();
        if self.pending.is_empty() {
            return Vec::new();
        }
        vec![ReplyPiece::Text(space + &std::mem::take(&mut self.pending))]
    }

    /// Takes the first `length` pending bytes as text. After a call, trailing
    /// whitespace waits for text to follow.
    fn emit_text(&mut self, length: usize, pieces: &mut Vec<ReplyPiece>) {
        if length == 0 {
            return;
        }
        let text: String = self.pending.drain(..length).collect();
        if !self.called {
            pieces.push(ReplyPiece::Text(text));
            return;
        }
        let solid = text.trim_end().len();
        if solid == 0 {
            self.space.push_str(&text);
            return;
        }
        let mut joined = std::mem::take(&mut self.space);
        joined.push_str(&text[..solid]);
        self.space.push_str(&text[solid..]);
        pieces.push(ReplyPiece::Text(joined));
    }

    /// The call the pending text, which starts with [`OPEN`], holds.
    fn block(&mut self) -> Block {
        let rest = &self.pending[OPEN.len()..];
        let Some(header) = HEADERS.iter().find(|header| rest.starts_with(**header)) else {
            return match HEADERS.iter().any(|header| header.starts_with(rest)) {
                true => Block::Incomplete,
                false => Block::Text(OPEN.len()),
            };
        };
        let name_start = OPEN.len() + header.len();
        let (name_end, body_start) = match self.scan.name {
            Some(found) => found,
            None => {
                let Some((at, length)) = self.seek(name_start, NAME_END) else {
                    return Block::Incomplete;
                };
                let found = (at, at + length);
                self.scan = Scan {
                    name: Some(found),
                    from: found.1,
                };
                found
            }
        };
        let Some((body_end, end_length)) = self.seek(body_start, BLOCK_END) else {
            return Block::Incomplete;
        };
        let length = body_end + end_length;
        let name = self.pending[name_start..name_end].trim();
        if name.is_empty() {
            return Block::Text(length);
        }
        let body = self.pending[body_start..body_end].replace("\r\n", "\n");
        let call = ReplyPiece::Call {
            name: name.to_owned(),
            arguments: self.arguments(name, &body),
        };
        Block::Call(call, length)
    }

    /// Where the first of `marks` at or after `start` is, and its length. A
    /// search that finds none resumes where a mark could still begin.
    fn seek(&mut self, start: usize, marks: [&str; 2]) -> Option<(usize, usize)> {
        let from = self.scan.from.max(start);
        let tail = &self.pending[from..];
        let found = marks
            .iter()
            .filter_map(|mark| Some((tail.find(mark)?, mark.len())))
            .min();
        #[cfg(test)]
        {
            self.scanned += found.map_or(tail.len(), |(at, length)| at + length);
        }
        if let Some((at, length)) = found {
            return Some((from + at, length));
        }
        let longest = marks.iter().map(|mark| mark.len()).max().unwrap_or(1);
        let mut next = self.pending.len().saturating_sub(longest - 1).max(from);
        while !self.pending.is_char_boundary(next) {
            next -= 1;
        }
        self.scan.from = next;
        None
    }

    fn arguments(&self, function: &str, body: &str) -> String {
        let properties = self
            .functions
            .iter()
            .find(|(name, _)| name == function)
            .map(|(_, properties)| properties);
        let mut arguments = Members::default();
        let mut rest = body;
        let mut at_start = true;
        loop {
            let found = match at_start && rest.starts_with(PARAMETER_START) {
                true => Some(PARAMETER_START.len()),
                false => rest
                    .find("\n<parameter=")
                    .map(|at| at + 1 + PARAMETER_START.len()),
            };
            at_start = false;
            let Some(key_start) = found else { break };
            let after = &rest[key_start..];
            let Some((key_length, gap)) = first_line_end(after, ">") else {
                break;
            };
            let value_start = key_length + gap;
            let Some(value_length) = after[value_start..].find(PARAMETER_END) else {
                break;
            };
            let key = &after[..key_length];
            let raw = &after[value_start..value_start + value_length];
            let schema = properties.and_then(|properties| properties.get(key));
            arguments.set(key.to_owned(), typed(raw, schema));
            rest = &after[value_start + value_length + PARAMETER_END.len()..];
        }
        OrderedJson::Object(arguments.list).to_string()
    }
}

/// The length of the longest tail of `text` that could begin [`OPEN`].
fn partial_open(text: &str) -> usize {
    (1..OPEN.len())
        .rev()
        .find(|length| text.ends_with(&OPEN[..*length]))
        .unwrap_or(0)
}

/// Where `mark` followed by a line end first is, and the length of both.
fn first_line_end(text: &str, mark: &str) -> Option<(usize, usize)> {
    text.match_indices(mark).find_map(|(at, _)| {
        let after = &text[at + mark.len()..];
        let line_end = ["\n", "\r\n"].iter().find(|end| after.starts_with(**end))?;
        Some((at, mark.len() + line_end.len()))
    })
}

/// The JSON type a schema asks for, as far as tool parameters name one.
fn schema_type(schema: &Value) -> Option<String> {
    let schema = schema.as_object()?;
    match schema.get("type") {
        Some(Value::String(kind)) => return Some(kind.to_lowercase()),
        Some(Value::Array(kinds)) => {
            let kind = kinds.iter().find(|kind| *kind != "null");
            return Some(match kind {
                Some(Value::String(kind)) => kind.to_lowercase(),
                Some(other) => other.to_string(),
                None => "null".to_owned(),
            });
        }
        _ => {}
    }
    for union in ["anyOf", "oneOf"] {
        if let Some(Value::Array(choices)) = schema.get(union) {
            return choices
                .iter()
                .filter_map(schema_type)
                .find(|kind| !kind.is_empty() && kind != "null");
        }
    }
    if schema.contains_key("properties") {
        return Some("object".to_owned());
    }
    if schema.contains_key("items") {
        return Some("array".to_owned());
    }
    let Some(Value::Array(values)) = schema.get("enum") else {
        return None;
    };
    let values: Vec<&Value> = values.iter().filter(|value| !value.is_null()).collect();
    let all = |test: fn(&Value) -> bool| values.iter().all(|value| test(value));
    let kind = if values.is_empty() {
        "null"
    } else if all(Value::is_string) {
        "string"
    } else if all(Value::is_boolean) {
        "boolean"
    } else if all(|value| value.is_i64() || value.is_u64()) {
        "integer"
    } else if all(Value::is_number) {
        "number"
    } else {
        return None;
    };
    Some(kind.to_owned())
}

/// `raw` as the schema types it; the text itself where it does not fit.
fn typed(raw: &str, schema: Option<&Value>) -> OrderedJson {
    let text = || OrderedJson::Text(raw.to_owned());
    let kind = schema.and_then(schema_type);
    if kind.as_deref() == Some("string") {
        return text();
    }
    let Ok(value) = OrderedJson::parse(raw) else {
        return text();
    };
    match (kind.as_deref(), value) {
        (Some("integer"), value @ (OrderedJson::Integer(_) | OrderedJson::LongInteger(_)))
        | (
            Some("number"),
            value @ (OrderedJson::Integer(_) | OrderedJson::LongInteger(_) | OrderedJson::Float(_)),
        )
        | (Some("boolean"), value @ OrderedJson::Bool(_))
        | (Some("object"), value @ OrderedJson::Object(_))
        | (Some("array"), value @ OrderedJson::Array(_))
        | (Some("null"), value @ OrderedJson::Null) => value,
        // A larger float may stand for another integer than the text says.
        (Some("integer"), OrderedJson::Float(number))
            if number.fract() == 0.0 && number.abs() < EXACT_FLOAT =>
        {
            OrderedJson::Integer(number as i128)
        }
        (Some("integer" | "number" | "boolean" | "object" | "array" | "null"), _) => text(),
        (_, value) => value,
    }
}

#[cfg(test)]
#[path = "qwen_reply_tests.rs"]
mod tests;
