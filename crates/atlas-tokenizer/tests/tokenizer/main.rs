#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

//! `synthetic`, `refusals` and `streaming` use a tiny hand-made tokenizer and
//! always run. `golden` compares against vectors from the Hugging Face
//! `tokenizers` library and needs the real `tokenizer.json`.

mod chat;
mod chat_ml;
mod chat_v41;
mod compressed;
mod control;
mod golden;
mod qwen;
mod qwen_reply;
mod qwen_thinking;
mod qwen_tools;
mod refusals;
mod streaming;
mod support;
mod synthetic;
