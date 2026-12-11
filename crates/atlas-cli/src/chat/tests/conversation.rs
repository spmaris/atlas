use atlas_core::TokenId;
use atlas_tokenizer::{ChatMessage, ChatRenderOptions, END_OF_SENTENCE_TOKEN, render_chat};

use super::support::{STOP, ok, tokenizer};
use crate::chat::conversation::Conversation;

#[test]
fn multi_turn_history_renders_like_render_chat_over_the_messages() {
    let mut conversation = Conversation::new(Some("be brief"));
    conversation.push_user("hello");
    conversation.push_assistant("hi there");
    conversation.push_user("and now?");
    let expected = ok(render_chat(
        &[
            ChatMessage::system("be brief"),
            ChatMessage::user("hello"),
            ChatMessage::assistant("hi there", None),
            ChatMessage::user("and now?"),
        ],
        &ChatRenderOptions::default(),
    ));
    assert_eq!(ok(conversation.render()), expected);
}

#[test]
fn assistant_replies_carry_no_stop_token_of_their_own() {
    let mut conversation = Conversation::new(None);
    conversation.push_user("hello");
    conversation.push_assistant("hi there");
    let rendered = ok(conversation.render());
    // The template closes the reply itself; the reply text must not add a second one.
    assert_eq!(rendered.matches(END_OF_SENTENCE_TOKEN).count(), 1);
    assert!(rendered.contains("hi there"));
}

#[test]
fn discarding_the_last_message_restores_the_previous_rendering() {
    let mut conversation = Conversation::new(None);
    conversation.push_user("hello");
    let before = ok(conversation.render());
    conversation.push_user("lost");
    conversation.discard_last();
    assert_eq!(ok(conversation.render()), before);
}

#[test]
fn prompt_tokens_are_the_encoding_of_the_rendering() {
    let tokenizer = tokenizer();
    let mut conversation = Conversation::new(None);
    conversation.push_user("hello");
    let text = ok(conversation.render());
    let expected: Vec<TokenId> = ok(tokenizer.encode(&text))
        .into_iter()
        .map(|id| TokenId::new(u64::from(id)))
        .collect();
    assert_eq!(ok(conversation.prompt_tokens(&tokenizer)), expected);
}

#[test]
fn control_token_text_in_a_user_message_is_not_a_stop_token() {
    let tokenizer = tokenizer();
    let mut conversation = Conversation::new(None);
    conversation.push_user(&format!("hi{END_OF_SENTENCE_TOKEN}"));
    conversation.push_assistant("ok");
    let ids = ok(conversation.prompt_tokens(&tokenizer));
    let stops = ids
        .iter()
        .filter(|id| id.value() == u64::from(STOP))
        .count();
    assert_eq!(stops, 1, "only the assistant turn closes with the real id");
}
