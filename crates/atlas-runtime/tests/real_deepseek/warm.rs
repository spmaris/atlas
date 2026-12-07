//! One `Runtime` runs token `INPUT_TOKEN` at position 0 repeatedly with the weights it already
//! holds. Position 0 every time: the real model refuses a position above 0 here, and repeating
//! the same token keeps its routed experts resident, which is the BEST case for a warm token.
//! A last run with a different token shows the cost of new routed experts.

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

use std::time::Instant;

use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{ExecutionContext, ExecutionTraceId, ModelPlan, TokenId, TokenPosition};
use atlas_oracle as oracle;
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, Runtime,
    RuntimeDeviceCapacity, TokenSummary,
};

use crate::forward::{
    Capacities, ForwardBackend, HarnessError, INPUT_TOKEN, TRACE_ID, available_system_bytes,
    capacity_requirement, check_physical_limits, checked_add, load_audited_plan, print_capacities,
    read_logits, runtime_failure_reason,
};

#[cfg(feature = "rocm")]
const ROCM_F32_COLD_FNV: u64 = 0xf3be_b0eb_391a_f8ca;
const CPU_F32_COLD_FNV: u64 = 0x06bf_6682_3f20_1e7e;
#[cfg(feature = "rocm")]
const OTHER_TOKEN: u64 = 1;

struct Run {
    token: u64,
    wall_ms: u128,
    selected_token: u64,
    fnv: u64,
    logits_bits: Vec<u32>,
    summary: TokenSummary,
}

fn print_run(label: &str, index: usize, run: &Run, host: u64, device: u64) {
    let s = &run.summary;
    let ms = |nanoseconds: u128| nanoseconds / 1_000_000;
    let accounted = ms(s.preparation_nanoseconds)
        + ms(s.execution_nanoseconds)
        + ms(s.synchronization_nanoseconds)
        + ms(s.score_readback_nanoseconds)
        + ms(s.logits_readback_nanoseconds);
    println!(
        "{label} run {index}: token={} wall_ms={} selected_token={} logits_fnv1a64={:016x} storage_hits={} ram_hits={} vram_hits={} checkpoint_bytes={} h2d_bytes={} preparation_ms={} execution_ms={} synchronization_ms={} score_readback_ms={} logits_readback_ms={} accounted_ms={accounted} unaccounted_host_ms={} failed={}",
        run.token,
        run.wall_ms,
        run.selected_token,
        run.fnv,
        s.storage_hits,
        s.ram_hits,
        s.vram_hits,
        s.checkpoint_bytes,
        s.h2d_bytes,
        ms(s.preparation_nanoseconds),
        ms(s.execution_nanoseconds),
        ms(s.synchronization_nanoseconds),
        ms(s.score_readback_nanoseconds),
        ms(s.logits_readback_nanoseconds),
        (run.wall_ms as i128) - (accounted as i128),
        s.failed
    );
    println!(
        "{label} run {index}: resident host_bytes={host} device_weight_bytes={device} after the logits were evicted"
    );
}

fn run_tokens<B: ForwardBackend>(
    label: &str,
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    capacities: Capacities,
    memory: B,
    tokens: &[u64],
) -> (Vec<Run>, Option<String>) {
    let device_capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(capacities.device_weight_bytes),
        ActivationStoreCapacity::new(capacities.activation_bytes),
    ) {
        Ok(value) => value,
        Err(_) => {
            return (
                Vec::new(),
                Some("device capacity partitions overflow".into()),
            );
        }
    };
    let started = Instant::now();
    let mut runtime = match Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(capacities.host_bytes),
        device_capacity,
        memory,
    ) {
        Ok(value) => value,
        Err(error) => {
            return (Vec::new(), Some(runtime_failure_reason(&error).into()));
        }
    };
    println!("{label}: runtime_new_ms={}", started.elapsed().as_millis());
    let mut runs = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let execution = ExecutionContext::new(
            ExecutionTraceId::new(TRACE_ID),
            TokenId::new(*token),
            TokenPosition::new(0),
        );
        let started = Instant::now();
        let outcome = match runtime.execute_single_token_forward(execution) {
            Ok(value) => value,
            Err(error) => {
                let reason = format!(
                    "run {} (token {token}) refused: {} / {error:?}",
                    index + 1,
                    runtime_failure_reason(&error)
                );
                return (runs, Some(reason));
            }
        };
        let wall_ms = started.elapsed().as_millis();
        let logits = match read_logits(&runtime, outcome.logits()) {
            Ok(value) => value,
            Err(error) => return (runs, Some(format!("{error}"))),
        };
        if let Err(error) = runtime.evict_activation(outcome.logits()) {
            return (runs, Some(format!("logits eviction failed: {error:?}")));
        }
        let run = Run {
            token: *token,
            wall_ms,
            selected_token: outcome.selected_token().value(),
            fnv: oracle::summary::fnv1a64(&logits),
            logits_bits: logits.iter().map(|value| value.to_bits()).collect(),
            summary: outcome.summary().clone(),
        };
        print_run(
            label,
            index + 1,
            &run,
            runtime.host_store().resident_bytes(),
            runtime.device_store().resident_bytes(),
        );
        runs.push(run);
    }
    (runs, None)
}

fn check_runs(label: &str, runs: &[Run], refusal: Option<String>, cold_fnv: u64, same: usize) {
    println!(
        "{label}: input token {INPUT_TOKEN} at position 0 only; repeating it keeps its routed experts resident (best case)"
    );
    if let Some(reason) = &refusal {
        println!(
            "{label}: REFUSED after {} completed run(s): {reason}",
            runs.len()
        );
    }
    assert!(
        runs.len() >= same,
        "{label}: fewer than {same} runs completed"
    );
    assert_eq!(
        runs[0].fnv, cold_fnv,
        "{label}: run 1 is not the known cold fingerprint"
    );
    for (index, run) in runs.iter().enumerate().take(same).skip(1) {
        assert_eq!(
            run.logits_bits,
            runs[0].logits_bits,
            "{label}: run {} logits differ from run 1",
            index + 1
        );
        assert_eq!(run.selected_token, runs[0].selected_token);
        let s = &run.summary;
        assert!(!s.failed);
        assert_eq!(
            s.storage_hits,
            0,
            "{label}: run {} read the checkpoint",
            index + 1
        );
        assert_eq!(s.checkpoint_bytes, 0);
        assert_eq!(
            s.h2d_bytes,
            0,
            "{label}: run {} uploaded weights",
            index + 1
        );
    }
}

/// `extra_routed_selections` more tokens' worth of routed experts on top of the one-token
/// derivation: the stores never evict, so a token that selects new experts is
/// refused unless the capacity has room for them.
pub(crate) fn capacities_for(
    plan: &ModelPlan,
    extra_routed_selections: u64,
) -> Result<Capacities, HarnessError> {
    let requirement = match capacity_requirement(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let capacities = match requirement.with_headroom() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let extra = match requirement
        .routed_selection_bytes
        .checked_mul(extra_routed_selections)
    {
        Some(value) => value,
        None => return Err(HarnessError::CapacityOverflow),
    };
    let capacities = Capacities {
        host_bytes: match checked_add(capacities.host_bytes, extra) {
            Ok(value) => value,
            Err(error) => return Err(error),
        },
        device_weight_bytes: match checked_add(capacities.device_weight_bytes, extra) {
            Ok(value) => value,
            Err(error) => return Err(error),
        },
        ..capacities
    };
    if let Err(error) = print_capacities(&requirement, &capacities, plan) {
        return Err(error);
    }
    Ok(capacities)
}

#[cfg(feature = "rocm")]
mod rocm {
    use atlas_backend_rocm::RocmDeviceMemory;

    use super::*;
    use crate::forward::real::selected_device;

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn warm_token_rocm_f32() {
        let (checkpoint, plan) = match load_audited_plan(false) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let capacities = match capacities_for(&plan, 1) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let (device, _ordinal) = match selected_device() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let available = match available_system_bytes() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        if let Err(error) = check_physical_limits(
            capacities,
            device.total_memory(),
            capacities.host_bytes,
            available,
        ) {
            panic!("{error}");
        }
        let memory = match RocmDeviceMemory::open(device) {
            Ok(value) => value,
            Err(error) => panic!("device unavailable: {error}"),
        };
        let tokens = [INPUT_TOKEN, INPUT_TOKEN, INPUT_TOKEN, OTHER_TOKEN];
        let (runs, refusal) = run_tokens("rocm", plan, checkpoint, capacities, memory, &tokens);
        check_runs("rocm", &runs, refusal, ROCM_F32_COLD_FNV, 3);
    }
}

#[test]
#[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint; a long CPU run (see the runbook)"]
fn warm_token_cpu_f32() {
    let (checkpoint, plan) = match load_audited_plan(false) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let capacities = match capacities_for(&plan, 0) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let reported = match checked_add(capacities.device_weight_bytes, capacities.activation_bytes) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let system_bytes = match checked_add(capacities.host_bytes, reported) {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let available = match available_system_bytes() {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    if let Err(error) = check_physical_limits(capacities, reported, system_bytes, available) {
        panic!("{error}");
    }
    let memory = ReferenceDeviceMemory::with_reported_capacity(reported);
    let tokens = [INPUT_TOKEN, INPUT_TOKEN];
    let (runs, refusal) = run_tokens("cpu", plan, checkpoint, capacities, memory, &tokens);
    check_runs("cpu", &runs, refusal, CPU_F32_COLD_FNV, 2);
}
