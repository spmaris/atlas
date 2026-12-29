pub(crate) mod api_error;
pub(crate) mod args;
pub(crate) mod job;
mod message;
mod prompt_plan;
mod reply;
pub(crate) mod request;
pub(crate) mod response;
pub(crate) mod routes;
pub(crate) mod sink;
pub(crate) mod stops;
pub(crate) mod streams;
#[cfg(test)]
mod tests;
mod thinking;
pub(crate) mod worker;

use std::{
    future::Future,
    net::{SocketAddr, TcpListener},
    path::Path,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};

pub use args::ServeArgs;
use routes::{AppState, Model};
use worker::{Engine, Launch};

use crate::{
    chat::{
        args::{arithmetic_of, summation_of},
        build::{self, Target},
    },
    error::CliError,
    gguf_model::ModelFiles,
    model_family::ModelFamily,
};

pub(crate) fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

/// The served model id: the checkpoint directory's name.
pub(crate) fn model_id(checkpoint: &Path) -> String {
    let named = checkpoint
        .file_name()
        .map(|name| name.to_string_lossy().into_owned());
    match named {
        Some(name) => name,
        None => match checkpoint.canonicalize() {
            Ok(path) => path.file_name().map_or_else(
                || "atlas".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            ),
            Err(_) => "atlas".to_owned(),
        },
    }
}

/// How the server runs: its queue and the model thread's start.
pub(crate) struct Service {
    pub model: Model,
    pub queue: usize,
    pub stop_token: u32,
    pub launch: Launch,
}

/// Starts the model thread, then answers HTTP on `listener` until `shutdown`
/// resolves; `ready` sees the address once the runtime is built.
pub(crate) fn serve_on(
    listener: TcpListener,
    service: Service,
    ready: impl FnOnce(SocketAddr),
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), CliError> {
    let address = match listener.local_addr() {
        Ok(value) => value,
        Err(source) => return Err(CliError::ServeIo(source)),
    };
    if let Err(source) = listener.set_nonblocking(true) {
        return Err(CliError::ServeIo(source));
    }
    let worker = match worker::spawn(
        service.queue,
        Arc::clone(&service.model.tokenizer),
        service.stop_token,
        service.launch,
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .thread_name("atlas-http")
        .enable_io()
        .build()
    {
        Ok(value) => value,
        Err(source) => return Err(CliError::ServeIo(source)),
    };
    let state = AppState::new(service.model, worker.jobs, service.queue);
    ready(address);
    let served = runtime.block_on(async move {
        let listener = match tokio::net::TcpListener::from_std(listener) {
            Ok(value) => value,
            Err(source) => return Err(source),
        };
        axum::serve(listener, routes::router(state))
            .with_graceful_shutdown(shutdown)
            .await
    });
    drop(runtime);
    // The router and its job sender are gone, so the model thread's loop ends.
    let joined = worker.thread.join();
    match (served, joined) {
        (Err(source), _) => Err(CliError::ServeIo(source)),
        (Ok(()), Err(_)) => Err(CliError::ServeWorkerStopped),
        (Ok(()), Ok(())) => Ok(()),
    }
}

/// The host bytes `--park-ram` asks for, refused where nothing could be parked.
fn parking_bytes(args: &ServeArgs, family: ModelFamily) -> Result<Option<u64>, CliError> {
    let Some(gibibytes) = args.park_ram else {
        return Ok(None);
    };
    if family != ModelFamily::Qwen4 {
        return Err(CliError::ParkingUnavailable("a Qwen4 checkpoint"));
    }
    if args.streams > 1 {
        return Err(CliError::ParkingUnavailable("--streams 1"));
    }
    match gibibytes.checked_mul(1 << 30) {
        Some(bytes) => Ok(Some(bytes)),
        None => Err(CliError::BudgetOverflow {
            quantity: "--park-ram",
        }),
    }
}

/// The service `args` asks for; its launch reads the weights.
fn service(args: &ServeArgs) -> Result<Service, CliError> {
    let family = match ModelFamily::detect(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if args.streams > 1 && family != ModelFamily::Qwen4 {
        return Err(CliError::ServeStreamsUnsupported {
            family: family.description().name,
        });
    }
    let parking_bytes = match parking_bytes(args, family) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let (tokenizer, stop_token) = match family.load_tokenizer(args.files()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let context_rows = match family.context_rows(args.files(), args.context) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let tokenizer = Arc::new(tokenizer);
    let model = Model {
        id: model_id(&args.checkpoint),
        tokenizer: Arc::clone(&tokenizer),
        render: family.render_options(),
        context_rows,
        default_max_tokens: args.default_max_tokens,
        created: unix_seconds(),
    };
    let (checkpoint, ple) = (args.checkpoint.clone(), args.ple.clone());
    let (backend, select, numerics) = (args.backend, args.select, args.numerics);
    let summation = summation_of(args.parallel_sum);
    let arithmetic = arithmetic_of(args.precise);
    let streams = args.streams;
    let launch: Launch = Box::new(move |jobs| {
        let target = Target {
            family,
            files: ModelFiles::new(&checkpoint, ple.as_ref()),
            tokenizer: &tokenizer,
            backend,
            select,
            numerics,
            summation,
            arithmetic,
            context_rows,
            reuse: streams == 1,
            parking_bytes,
            draft: None,
            host_layers: None,
        };
        if streams > 1 {
            return build::run_streams_target(&target, streams, &mut |set, device| {
                tracing::info!(backend = device.backend, device = %device.name, streams, "model ready");
                jobs(Engine::Streams(set))
            });
        }
        build::run_target(&target, &mut |generate, device, _preload, _resident| {
            tracing::info!(backend = device.backend, device = %device.name, "model ready");
            jobs(Engine::Single(generate))
        })
    });
    Ok(Service {
        model,
        queue: usize::try_from(args.queue).unwrap_or(usize::MAX),
        stop_token,
        launch,
    })
}

pub fn run(args: &ServeArgs) -> Result<(), CliError> {
    let service = match service(args) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let address = format!("{}:{}", args.host, args.port);
    let listener = match TcpListener::bind(&address) {
        Ok(value) => value,
        Err(source) => return Err(CliError::ServeBind { address, source }),
    };
    if let Ok(bound) = listener.local_addr()
        && !bound.ip().is_loopback()
    {
        tracing::warn!(address = %bound, "serving on a non-loopback address without authentication");
    }
    let context_rows = service.model.context_rows;
    let id = service.model.id.clone();
    serve_on(
        listener,
        service,
        |bound| tracing::info!(model = %id, context_rows, "serving on http://{bound}"),
        std::future::pending(),
    )
}
