use std::{fs, path::Path};

pub struct TwoShardFixture {
    pub manifest: std::path::PathBuf,
    _directory: tempfile::TempDir,
}

pub fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[u64], &[u8])]) {
    let mut offset = 0_u64;
    let mut entries = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = offset + bytes.len() as u64;
        entries.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
        );
        offset = end;
        payload.extend_from_slice(bytes);
    }
    let header = require_ok(serde_json::to_vec(&entries));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    require_ok(fs::write(path, file));
}

pub fn two_shard_checkpoint() -> TwoShardFixture {
    let directory = require_ok(tempfile::tempdir());
    write_safetensors(
        &directory.path().join("model-00001-of-00002.safetensors"),
        &[(
            "model.layers.0.experts.0.down.weight",
            "F16",
            &[2_u64],
            &[0, 0, 0, 0],
        )],
    );
    write_safetensors(
        &directory.path().join("model-00002-of-00002.safetensors"),
        &[("model.embed_tokens.weight", "F32", &[1_u64], &[0, 0, 0, 0])],
    );
    let manifest = directory.path().join("model.safetensors.index.json");
    require_ok(fs::write(
        &manifest,
        r#"{"weight_map":{"model.embed_tokens.weight":"model-00002-of-00002.safetensors","model.layers.0.experts.0.down.weight":"model-00001-of-00002.safetensors"}}"#,
    ));
    TwoShardFixture {
        manifest,
        _directory: directory,
    }
}

pub struct CapturedEvent {
    pub message: String,
    pub fields: std::collections::BTreeMap<String, String>,
}

#[derive(Default)]
struct FieldVisitor {
    fields: std::collections::BTreeMap<String, String>,
}

impl tracing::field::Visit for FieldVisitor {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.fields
            .insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.fields
            .insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.fields
            .insert(field.name().to_owned(), value.to_string());
    }
}

#[derive(Clone)]
struct CaptureLayer {
    sink: std::sync::Arc<std::sync::Mutex<Vec<CapturedEvent>>>,
}

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CaptureLayer {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _context: tracing_subscriber::layer::Context<'_, S>,
    ) {
        let mut visitor = FieldVisitor::default();
        event.record(&mut visitor);
        let message: String = visitor.fields.remove("message").unwrap_or_default();
        match self.sink.lock() {
            Ok(mut events) => events.push(CapturedEvent {
                message,
                fields: visitor.fields,
            }),
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        }
    }
}

pub fn capture_diagnostics<T>(body: impl FnOnce() -> T) -> (T, Vec<CapturedEvent>) {
    use tracing_subscriber::layer::SubscriberExt;

    let sink = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let layer = CaptureLayer {
        sink: std::sync::Arc::clone(&sink),
    };
    let subscriber = tracing_subscriber::registry().with(layer);
    let value = tracing::subscriber::with_default(subscriber, body);
    let events = match std::sync::Arc::try_unwrap(sink) {
        Ok(mutex) => match mutex.into_inner() {
            Ok(events) => events,
            Err(error) => panic!("diagnostic capture is poisoned: {error:?}"),
        },
        Err(_) => panic!("diagnostic capture outlived its subscriber"),
    };
    (value, events)
}

#[must_use]
pub fn find_event<'a>(events: &'a [CapturedEvent], message: &str) -> &'a CapturedEvent {
    match events.iter().find(|event| event.message == message) {
        Some(value) => value,
        None => {
            let seen: Vec<&str> = events.iter().map(|event| event.message.as_str()).collect();
            panic!("no event named {message:?}; captured {seen:?}")
        }
    }
}

#[must_use]
pub fn field<'a>(event: &'a CapturedEvent, name: &str) -> &'a str {
    match event.fields.get(name) {
        Some(value) => value.as_str(),
        None => {
            let seen: Vec<&String> = event.fields.keys().collect();
            panic!(
                "event {:?} has no field {name:?}; has {seen:?}",
                event.message
            )
        }
    }
}
