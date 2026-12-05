mod buffer;

use std::{
    io::{self, Write},
    sync::{
        Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
};

use clap::ValueEnum;
use thiserror::Error;
use tracing_subscriber::EnvFilter;

use buffer::{CAPACITY, LogBuffer};

#[derive(Debug, Error)]
pub(crate) enum LoggingError {
    #[error("diagnostic filter is invalid")]
    InvalidFilter(#[source] tracing_subscriber::filter::ParseError),
    #[error("diagnostic subscriber initialization failed")]
    Initialization(#[source] Box<dyn std::error::Error + Send + Sync>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    pub(crate) const fn as_filter(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warn => "warn",
            Self::Info => "info",
            Self::Debug => "debug",
            Self::Trace => "trace",
        }
    }
}

/// The explicit level when one is given. Otherwise chat and bench log `warn`, because
/// their per-token events would dominate standard error, and every other command
/// logs `info`.
pub(crate) const fn resolved_log_level(explicit: Option<LogLevel>, is_chat: bool) -> LogLevel {
    match explicit {
        Some(level) => level,
        None if is_chat => LogLevel::Warn,
        None => LogLevel::Info,
    }
}

pub(crate) fn initialize(filter: &str) -> Result<(), LoggingError> {
    let env_filter = match EnvFilter::try_new(filter) {
        Ok(value) => value,
        Err(source) => return Err(LoggingError::InvalidFilter(source)),
    };
    match tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(GatedStderr)
        .try_init()
    {
        Ok(()) => Ok(()),
        Err(source) => Err(LoggingError::Initialization(source)),
    }
}

/// Whether diagnostics are held back because a full-screen interface owns the
/// terminal and anything written to stderr would corrupt its screen. Only
/// read or written while holding [`HELD`], so a line is either buffered before
/// the buffer is flushed or written directly after it.
static SUSPENDED: AtomicBool = AtomicBool::new(false);

static HELD: Mutex<LogBuffer> = Mutex::new(LogBuffer::new());

fn held() -> MutexGuard<'static, LogBuffer> {
    match HELD.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(crate) fn suspend(suspended: bool) {
    let mut buffer = held();
    SUSPENDED.store(suspended, Ordering::SeqCst);
    if suspended {
        return;
    }
    match buffer.drain_to(&mut io::stderr()) {
        // Stderr is the only place diagnostics go; a failure has nowhere to be reported.
        Ok(()) | Err(_) => {}
    }
}

struct GatedStderr;

struct GatedWriter;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for GatedStderr {
    type Writer = GatedWriter;

    fn make_writer(&'a self) -> Self::Writer {
        GatedWriter
    }
}

impl Write for GatedWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut buffer = held();
        if SUSPENDED.load(Ordering::SeqCst) {
            buffer.push(bytes, CAPACITY);
            return Ok(bytes.len());
        }
        io::stderr().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        let _buffer = held();
        if SUSPENDED.load(Ordering::SeqCst) {
            return Ok(());
        }
        io::stderr().flush()
    }
}

#[cfg(test)]
mod tests;
