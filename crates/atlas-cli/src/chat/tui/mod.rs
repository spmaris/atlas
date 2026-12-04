//! Generation blocks the thread, so the screen is redrawn from inside it: the
//! reply text goes through [`ScreenWriter`], which appends each streamed piece
//! to the view and draws once per piece. The same writer polls the keyboard
//! so Esc and Ctrl-C still quit while a reply is being generated.

mod view;

pub use view::View;

use std::{
    io::{self, Stdout, Write},
    time::Duration,
};

use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use ratatui::{
    Terminal,
    backend::{Backend, CrosstermBackend},
};

use super::session::{GenerateFn, Session, Settings};
use crate::{error::CliError, error_reporting::format_error_chain};
use atlas_tokenizer::Tokenizer;

/// Raw mode and the alternate screen, undone on drop so every exit path,
/// including an early error return or a panic unwinding, leaves the terminal usable.
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self, CliError> {
        if let Err(source) = enable_raw_mode() {
            return Err(CliError::Terminal(source));
        }
        let guard = Self;
        crate::logging::suspend(true);
        if let Err(source) = execute!(io::stdout(), EnterAlternateScreen) {
            return Err(CliError::Terminal(source));
        }
        Ok(guard)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        // The terminal is restored first: held diagnostics written to the
        // alternate screen would vanish with it.
        let left_screen = execute!(io::stdout(), LeaveAlternateScreen);
        let left_raw_mode = disable_raw_mode();
        crate::logging::suspend(false);
        if let Err(error) = left_screen {
            tracing::warn!(%error, "could not leave the alternate screen");
        }
        if let Err(error) = left_raw_mode {
            tracing::warn!(%error, "could not leave raw mode");
        }
    }
}

pub fn is_quit(key: &KeyEvent) -> bool {
    key.code == KeyCode::Esc
        || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
}

struct ScreenWriter<'a, B: Backend<Error = io::Error>> {
    terminal: &'a mut Terminal<B>,
    view: &'a mut View,
    quit: &'a mut bool,
}

impl<B: Backend<Error = io::Error>> Write for ScreenWriter<'_, B> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self.write_all(bytes) {
            Ok(()) => Ok(bytes.len()),
            Err(error) => Err(error),
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        let piece = match std::str::from_utf8(bytes) {
            Ok(value) => value,
            Err(error) => return Err(io::Error::new(io::ErrorKind::InvalidData, error)),
        };
        if !piece.is_empty() {
            self.view.append_reply(piece);
            if let Err(error) = self.terminal.draw(|frame| self.view.render(frame)) {
                return Err(error);
            }
        }
        self.poll_quit()
    }

    fn flush(&mut self) -> io::Result<()> {
        self.poll_quit()
    }
}

impl<B: Backend<Error = io::Error>> ScreenWriter<'_, B> {
    fn poll_quit(&mut self) -> io::Result<()> {
        match event::poll(Duration::ZERO) {
            Ok(true) => match event::read() {
                Ok(Event::Key(key)) if key.kind == KeyEventKind::Press && is_quit(&key) => {
                    *self.quit = true;
                    Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "chat interrupted",
                    ))
                }
                Ok(_) => Ok(()),
                Err(error) => Err(error),
            },
            Ok(false) => Ok(()),
            Err(error) => Err(error),
        }
    }
}

pub fn run(
    settings: &Settings,
    tokenizer: &Tokenizer,
    generate: &mut GenerateFn<'_>,
    backend: &str,
) -> Result<(), CliError> {
    let _guard = match TerminalGuard::enter() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let mut terminal = match Terminal::new(CrosstermBackend::new(io::stdout())) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Terminal(source)),
    };
    event_loop(&mut terminal, settings, tokenizer, generate, backend)
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    settings: &Settings,
    tokenizer: &Tokenizer,
    generate: &mut GenerateFn<'_>,
    backend: &str,
) -> Result<(), CliError> {
    let mut session = Session::new(settings, tokenizer);
    let mut view = View::new(backend);
    loop {
        if let Err(source) = terminal.draw(|frame| view.render(frame)) {
            return Err(CliError::Terminal(source));
        }
        let key = match event::read() {
            Ok(Event::Key(key)) if key.kind == KeyEventKind::Press => key,
            Ok(_) => continue,
            Err(source) => return Err(CliError::Terminal(source)),
        };
        if is_quit(&key) {
            return Ok(());
        }
        // A line feed reaches crossterm as Ctrl+J; terminals and pasted text
        // send it for Enter. Other control chords are not text.
        let code = match (key.code, key.modifiers.contains(KeyModifiers::CONTROL)) {
            (KeyCode::Char('j'), true) => KeyCode::Enter,
            (KeyCode::Char(_), true) => continue,
            (code, _) => code,
        };
        match code {
            KeyCode::Char(character) => view.type_char(character),
            KeyCode::Backspace => view.backspace(),
            KeyCode::Enter => {
                let text = match view.submit() {
                    Some(value) => value,
                    None => continue,
                };
                let mut quit = false;
                let mut writer = ScreenWriter {
                    terminal,
                    view: &mut view,
                    quit: &mut quit,
                };
                let result = session.turn(generate, &text, &mut writer);
                if quit {
                    return Ok(());
                }
                match result {
                    Ok(stats) => view.finish_turn(stats),
                    Err(error) => view.fail_turn(format_error_chain(&error)),
                }
            }
            _ => {}
        }
    }
}
