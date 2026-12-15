use atlas_runtime::GenerationStopReason;
use ratatui::{Terminal, backend::TestBackend, buffer::Buffer};

use crate::chat::{session::TurnStats, tui::View};

fn screen(view: &View, width: u16, height: u16) -> Vec<String> {
    let mut terminal = match Terminal::new(TestBackend::new(width, height)) {
        Ok(value) => value,
        Err(error) => panic!("test terminal: {error}"),
    };
    if let Err(error) = terminal.draw(|frame| view.render(frame)) {
        panic!("draw: {error}");
    }
    rows(terminal.backend().buffer())
}

fn rows(buffer: &Buffer) -> Vec<String> {
    let area = buffer.area;
    (0..area.height)
        .map(|y| {
            (0..area.width)
                .map(|x| buffer[(x, y)].symbol().to_owned())
                .collect::<String>()
                .trim_end()
                .to_owned()
        })
        .collect()
}

fn stats() -> TurnStats {
    TurnStats {
        prompt_tokens: 12,
        reused_tokens: 0,
        generated_tokens: 3,
        stop_reason: GenerationStopReason::StopToken,
        prompt_nanoseconds: 0,
        total_nanoseconds: 6_000_000,
        steps: Vec::new(),
        generated_window: None,
    }
}

#[test]
fn transcript_input_and_status_are_drawn() {
    let mut view = View::new("rocm");
    for character in "what is 2+2?".chars() {
        view.type_char(character);
    }
    let submitted = view.submit();
    assert_eq!(submitted.as_deref(), Some("what is 2+2?"));
    view.append_reply("4");
    view.finish_turn(stats());
    for character in "next".chars() {
        view.type_char(character);
    }
    let lines = screen(&view, 100, 12);
    assert!(lines.iter().any(|line| line.contains("you> what is 2+2?")));
    assert!(lines.iter().any(|line| line.contains("atlas> 4")));
    assert!(lines.iter().any(|line| line.contains("│next")));
    let status = &lines[11];
    assert!(status.contains("backend=rocm"), "{status}");
    assert!(status.contains("prompt_tokens=12"), "{status}");
    assert!(status.contains("generated_tokens=3"), "{status}");
    assert!(status.contains("ms/token=2.0"), "{status}");
    assert!(status.contains("stop=StopToken"), "{status}");
}

#[test]
fn a_failed_turn_shows_its_error_on_the_status_line() {
    let mut view = View::new("cpu");
    let _ = view.submit();
    view.type_char('x');
    let _ = view.submit();
    view.fail_turn("generation failed: operation 3 uses latent-sink attention".to_owned());
    let lines = screen(&view, 80, 10);
    assert_eq!(
        lines[9],
        "error: generation failed: operation 3 uses latent-sink attention"
    );
}

#[test]
fn a_long_error_is_wrapped_into_the_transcript_with_its_tail_visible() {
    let mut view = View::new("rocm");
    view.type_char('x');
    let _ = view.submit();
    let message = format!("generation failed: {} END-OF-ERROR", "word ".repeat(20));
    view.fail_turn(message);
    let lines = screen(&view, 40, 14);
    assert!(lines.iter().any(|line| line.contains("error> generation")));
    assert!(lines.iter().any(|line| line.contains("END-OF-ERROR")));
}

#[test]
fn the_input_box_says_so_while_a_reply_is_generated() {
    let mut view = View::new("rocm");
    view.type_char('x');
    let _ = view.submit();
    let busy = screen(&view, 60, 10);
    assert!(
        busy.iter()
            .any(|line| line.contains("generating... (Esc quits)"))
    );
    view.fail_turn("boom".to_owned());
    let idle = screen(&view, 60, 10);
    assert!(
        idle.iter()
            .any(|line| line.contains("message (Enter sends, Esc quits)"))
    );
}

#[test]
fn an_empty_line_is_not_submitted() {
    let mut view = View::new("cpu");
    view.type_char(' ');
    assert_eq!(view.submit(), None);
}

#[test]
fn a_long_reply_wraps_and_keeps_its_newest_rows_visible() {
    let mut view = View::new("cpu");
    view.type_char('q');
    let _ = view.submit();
    view.append_reply(&"abcdefghij".repeat(10));
    view.append_reply("\nTAIL");
    let lines = screen(&view, 22, 9);
    assert!(lines.iter().any(|line| line.contains("TAIL")));
    assert!(!lines.iter().any(|line| line.contains("you> q")));
}

#[test]
fn backspace_removes_the_last_typed_character() {
    let mut view = View::new("cpu");
    view.type_char('a');
    view.type_char('b');
    view.backspace();
    let lines = screen(&view, 40, 8);
    assert!(lines.iter().any(|line| line.contains("│a")));
    assert!(!lines.iter().any(|line| line.contains("│ab")));
}

#[test]
fn escape_and_control_c_quit_but_other_keys_do_not() {
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    let quit = |code, modifiers| crate::chat::tui::is_quit(&KeyEvent::new(code, modifiers));
    assert!(quit(KeyCode::Esc, KeyModifiers::NONE));
    assert!(quit(KeyCode::Char('c'), KeyModifiers::CONTROL));
    assert!(!quit(KeyCode::Char('c'), KeyModifiers::NONE));
    assert!(!quit(KeyCode::Enter, KeyModifiers::NONE));
}
