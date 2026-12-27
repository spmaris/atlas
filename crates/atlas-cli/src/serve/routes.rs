use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc::{SyncSender, TrySendError},
    },
    time::Instant,
};

use atlas_core::TokenId;
use atlas_tokenizer::{ChatRenderOptions, Tokenizer};
use axum::{
    Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use serde_json::{Value, json};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

use super::{
    api_error::ApiError,
    job::{Event, Job},
    reply::{Message, Reply},
    request::{self, ChatRequest},
    response::{self, Header},
    thinking,
};
use crate::{chat::conversation::Conversation, error::CliError};

const BODY_LIMIT: usize = 64 << 20;

/// What the HTTP side knows about the served model.
pub struct Model {
    pub id: String,
    pub tokenizer: Arc<Tokenizer>,
    pub render: ChatRenderOptions,
    pub context_rows: u64,
    pub default_max_tokens: u64,
    pub created: u64,
}

struct Shared {
    model: Model,
    jobs: SyncSender<Job>,
    queue: usize,
    next_id: AtomicU64,
}

#[derive(Clone)]
pub struct AppState(Arc<Shared>);

impl AppState {
    pub fn new(model: Model, jobs: SyncSender<Job>, queue: usize) -> Self {
        Self(Arc::new(Shared {
            model,
            jobs,
            queue,
            next_id: AtomicU64::new(0),
        }))
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .with_state(state)
}

fn json_response(status: StatusCode, value: &Value) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        value.to_string(),
    )
        .into_response()
}

fn error_response(error: &ApiError) -> Response {
    json_response(error.status, &error.body())
}

async fn health() -> Response {
    json_response(StatusCode::OK, &json!({"status": "ok"}))
}

async fn models(State(state): State<AppState>) -> Response {
    let model = &state.0.model;
    json_response(StatusCode::OK, &response::models(&model.id, model.created))
}

fn prompt(model: &Model, request: &ChatRequest) -> Result<Vec<TokenId>, ApiError> {
    let options = thinking::render_options(&model.render, request.thinking);
    let mut conversation = Conversation::with_options(None, options);
    for message in &request.messages {
        conversation.push(message.clone());
    }
    match conversation.prompt_tokens(&model.tokenizer) {
        Ok(value) => Ok(value),
        Err(error @ CliError::ChatTemplate(_)) => Err(ApiError::invalid(
            crate::error_reporting::format_error_chain(&error),
            Some("messages"),
        )),
        Err(error) => Err(ApiError::generation(
            crate::error_reporting::format_error_chain(&error),
        )),
    }
}

/// The reply budget: the request's or the default, cut to the rows left.
fn reply_budget(model: &Model, prompt: u64, asked: Option<u64>) -> Result<u64, ApiError> {
    let context = model.context_rows;
    if prompt > context {
        return Err(ApiError::invalid(
            // Clients compact on these words.
            format!(
                "the prompt holds {prompt} tokens, which exceeds the context window of {context}"
            ),
            Some("messages"),
        )
        .with_code("context_length_exceeded"));
    }
    // A reply of n tokens needs prompt + n - 1 rows: the last token is never forwarded.
    let left = context - prompt + 1;
    Ok(asked.unwrap_or(model.default_max_tokens).min(left))
}

fn header_for(state: &AppState) -> Header {
    let shared = &state.0;
    let serial = shared.next_id.fetch_add(1, Ordering::Relaxed);
    let created = super::unix_seconds();
    Header {
        id: format!("chatcmpl-{created:x}{serial:06x}"),
        created,
        model: shared.model.id.clone(),
    }
}

fn submit(
    state: &AppState,
    body: &[u8],
) -> Result<(ChatRequest, UnboundedReceiver<Event>), ApiError> {
    let shared = &state.0;
    let format = shared.model.render.format;
    let mut request = match request::parse(body, &shared.model.id, format) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let prompt = match prompt(&shared.model, &request) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let prompt_tokens = u64::try_from(prompt.len()).unwrap_or(u64::MAX);
    let max_tokens = match reply_budget(&shared.model, prompt_tokens, request.max_tokens) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (events, receiver) = unbounded_channel();
    let job = Job {
        prompt,
        max_tokens,
        selection: request.selection,
        stops: std::mem::take(&mut request.stops),
        tools: !request.tools.is_empty(),
        thinking: request.thinking.is_some(),
        events,
        submitted: Instant::now(),
    };
    match shared.jobs.try_send(job) {
        Ok(()) => Ok((request, receiver)),
        Err(TrySendError::Full(_)) => Err(ApiError::queue_full(shared.queue)),
        Err(TrySendError::Disconnected(_)) => Err(ApiError::unavailable()),
    }
}

async fn chat_completions(State(state): State<AppState>, body: Bytes) -> Response {
    let (request, receiver) = match submit(&state, &body) {
        Ok(value) => value,
        Err(error) => return error_response(&error),
    };
    let header = header_for(&state);
    let reply = Reply::new(&header, &request.tools);
    if request.stream {
        return stream(header, reply, receiver, request.include_usage);
    }
    collect(header, reply, receiver).await
}

async fn collect(
    header: Header,
    mut reply: Reply,
    mut receiver: UnboundedReceiver<Event>,
) -> Response {
    let mut message = Message::default();
    loop {
        match receiver.recv().await {
            Some(Event::Text(piece)) => message.add(reply.text(piece)),
            Some(Event::Reasoning(piece)) => message.add(vec![Reply::reasoning(piece)]),
            Some(Event::Done(mut finish)) => {
                message.add(reply.finish(&mut finish));
                return json_response(StatusCode::OK, &message.completion(&header, &finish));
            }
            Some(Event::Failed(message)) => {
                return error_response(&ApiError::generation(message));
            }
            None => return error_response(&ApiError::unavailable()),
        }
    }
}

struct Streaming {
    header: Header,
    reply: Reply,
    receiver: UnboundedReceiver<Event>,
    include_usage: bool,
    started: bool,
}

/// One chunk event per delta.
fn chunks(header: &Header, deltas: Vec<Value>) -> String {
    deltas
        .into_iter()
        .map(|delta| response::event(&response::chunk(header, delta, None)))
        .collect()
}

async fn next_event(
    mut state: Streaming,
) -> Option<(Result<String, Infallible>, Option<Streaming>)> {
    if !state.started {
        state.started = true;
        let first = response::chunk(
            &state.header,
            json!({"role": "assistant", "content": ""}),
            None,
        );
        return Some((Ok(response::event(&first)), Some(state)));
    }
    loop {
        let deltas = match state.receiver.recv().await {
            Some(Event::Text(piece)) => state.reply.text(piece),
            Some(Event::Reasoning(piece)) => vec![Reply::reasoning(piece)],
            Some(Event::Done(mut finish)) => {
                let mut text = chunks(&state.header, state.reply.finish(&mut finish));
                text.push_str(&response::closing_events(
                    &state.header,
                    &finish,
                    state.include_usage,
                ));
                return Some((Ok(text), None));
            }
            Some(Event::Failed(message)) => {
                let body = ApiError::generation(message).body();
                return Some((Ok(response::event(&body)), None));
            }
            None => return None,
        };
        // Text that may still be part of a call gives no chunk yet.
        if !deltas.is_empty() {
            return Some((Ok(chunks(&state.header, deltas)), Some(state)));
        }
    }
}

/// Dropping the body (a client that went away) drops the receiver, which
/// the model thread sees at its next token.
fn stream(
    header: Header,
    reply: Reply,
    receiver: UnboundedReceiver<Event>,
    include_usage: bool,
) -> Response {
    let initial = Some(Streaming {
        header,
        reply,
        receiver,
        include_usage,
        started: false,
    });
    let events = futures_util::stream::unfold(initial, |state| async move {
        match state {
            Some(state) => next_event(state).await,
            None => None,
        }
    });
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(events),
    )
        .into_response()
}
