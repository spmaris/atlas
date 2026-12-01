use thiserror::Error;
use tracing_subscriber::EnvFilter;

#[derive(Debug, Error)]
pub(crate) enum LoggingError {
    #[error("diagnostic filter is invalid")]
    InvalidFilter(#[source] tracing_subscriber::filter::ParseError),
    #[error("diagnostic subscriber initialization failed")]
    Initialization(#[source] Box<dyn std::error::Error + Send + Sync>),
}

pub(crate) fn initialize(filter: &str) -> Result<(), LoggingError> {
    let env_filter = match EnvFilter::try_new(filter) {
        Ok(value) => value,
        Err(source) => return Err(LoggingError::InvalidFilter(source)),
    };
    match tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_writer(std::io::stderr)
        .try_init()
    {
        Ok(()) => Ok(()),
        Err(source) => Err(LoggingError::Initialization(source)),
    }
}
