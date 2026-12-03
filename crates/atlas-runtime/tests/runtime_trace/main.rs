pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod deferred_synchronization;
mod device_spares;
mod expert_failure_trace;
mod forward_synthetic;
mod generation_trace;
mod kv_cache_shutdown;
mod payload_pool;
mod payload_prefetch;
mod routing_trace;
mod runtime_attention;
mod runtime_embedding;
mod runtime_linear;
mod runtime_path;
mod sampling;
mod sampling_generation;
mod synthetic_linear_path;
mod weight_eviction;
