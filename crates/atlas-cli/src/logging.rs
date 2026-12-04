use std::{
    io::{self, Write},
    sync::atomic::{AtomicBool, Ordering},
};

use clap::ValueEnum;
use thiserror::Error;
use tracing_subscriber::EnvFilter;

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

static SUSPENDED: AtomicBool = AtomicBool::new(false);

pub(crate) fn suspend(suspended: bool) {
    SUSPENDED.store(suspended, Ordering::SeqCst);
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
        if SUSPENDED.load(Ordering::SeqCst) {
            return Ok(bytes.len());
        }
        io::stderr().write(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        if SUSPENDED.load(Ordering::SeqCst) {
            return Ok(());
        }
        io::stderr().flush()
    }
}

#[cfg(test)]
mod tests;
