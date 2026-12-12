//! Every public execute action synchronizes its device work before returning, so a step's wall
//! time includes its GPU work. A routing step covers `Routing` and `SparseExperts` together
//! (`route_and_execute`).

#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

use atlas_core::ActivationId;
use atlas_runtime::{OperationInput, SchedulerAction, SchedulerActionOutcome, TokenExecution};

use super::stepped_slots::{executed, forward_error, put, slot};
use super::*;

struct StepTiming {
    index: usize,
    kind: &'static str,
    layer: Option<u32>,
    step_ns: u128,
    evict_ns: u128,
}

fn evict_timed<B: ForwardBackend>(
    runtime: &mut Runtime<B>,
    id: ActivationId,
    evict_ns: &mut u128,
) -> Result<(), HarnessError> {
    let started = Instant::now();
    let result = runtime.evict_activation(id);
    *evict_ns += started.elapsed().as_nanos();
    match result {
        Ok(_) => Ok(()),
        Err(error) => Err(forward_error(error)),
    }
}

fn operate<B: ForwardBackend>(
    runtime: &mut Runtime<B>,
    index: usize,
    input: OperationInput,
    execute: impl Fn(
        &mut Runtime<B>,
        SchedulerAction,
    ) -> Result<SchedulerActionOutcome, atlas_runtime::RuntimeError>,
) -> Result<SchedulerActionOutcome, HarnessError> {
    let actions = match runtime.next_actions(index, Some(input), None) {
        Ok(value) => value,
        Err(error) => return Err(forward_error(error)),
    };
    let mut output = None;
    for action in actions {
        match action {
            SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                match runtime.execute_scheduler_action(action) {
                    Ok(SchedulerActionOutcome::HostCacheHit { .. })
                    | Ok(SchedulerActionOutcome::DeviceCacheHit { .. }) => {}
                    Ok(_) => {
                        return Err(HarnessError::Forward {
                            reason: "a warm operation staged a group (not a cache hit)",
                        });
                    }
                    Err(error) => return Err(forward_error(error)),
                }
            }
            SchedulerAction::Execute { .. } => match execute(runtime, action) {
                Ok(outcome) => output = Some(outcome),
                Err(error) => return Err(forward_error(error)),
            },
            _ => {
                return Err(HarnessError::Forward {
                    reason: "an unexpected scheduler action for a non-routed operation",
                });
            }
        }
    }
    match output {
        Some(outcome) => Ok(outcome),
        None => Err(HarnessError::Forward {
            reason: "an operation produced no execute action",
        }),
    }
}

fn profile_token<B: ForwardBackend>(
    runtime: &mut Runtime<B>,
) -> Result<(Vec<StepTiming>, TokenSummary, ActivationId), HarnessError> {
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(TRACE_ID),
        TokenId::new(INPUT_TOKEN),
        TokenPosition::new(0),
    );
    let mut token = TokenExecution::new(execution);
    let mut slots: [Option<ActivationId>; 4] = [None; 4];
    let mut timings = Vec::new();
    let count = runtime.plan().operations().len();
    let mut index = 0_usize;
    while index < count {
        let kind = match runtime.plan().operations().get(index) {
            Some(operation) => operation.kind().clone(),
            None => {
                return Err(HarnessError::Forward {
                    reason: "operation index outside the plan",
                });
            }
        };
        let started = Instant::now();
        let mut evict_ns = 0_u128;
        let (label, layer, advance) = match kind {
            OperationKind::Embedding => {
                let output = match operate(
                    runtime,
                    index,
                    OperationInput::Token { execution },
                    |r, a| r.execute_embedding_scheduler_action(a),
                )
                .and_then(executed)
                {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = put(&mut slots, 0, output) {
                    return Err(error);
                }
                ("Embedding", None, 1)
            }
            OperationKind::StreamMix { layer, .. } => {
                let streams = match slot(&slots, 0) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let mixed_outcome = match operate(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: streams,
                    },
                    |r, a| r.execute_stream_scheduler_action(a),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                match mixed_outcome {
                    SchedulerActionOutcome::StreamMixed {
                        mixed,
                        coefficients,
                        ..
                    } => {
                        if let Err(error) = put(&mut slots, 1, coefficients) {
                            return Err(error);
                        }
                        if let Err(error) = put(&mut slots, 2, mixed) {
                            return Err(error);
                        }
                    }
                    _ => {
                        return Err(HarnessError::Forward {
                            reason: "StreamMix did not publish the mixed row",
                        });
                    }
                }
                ("StreamMix", Some(layer), 1)
            }
            OperationKind::Attention { layer } => {
                let mixed = match slot(&slots, 2) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let output = match operate(
                    runtime,
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: mixed,
                    },
                    |r, a| r.execute_attention_scheduler_action(a),
                )
                .and_then(executed)
                {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = put(&mut slots, 3, output) {
                    return Err(error);
                }
                if let Err(error) = evict_timed(runtime, mixed, &mut evict_ns) {
                    return Err(error);
                }
                slots[2] = slots[3].take();
                ("Attention", Some(layer), 1)
            }
            OperationKind::Routing { layer } => {
                let mixed = match slot(&slots, 2) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let output = match token.route_and_execute(runtime, index, index + 1, mixed) {
                    Ok((_, outcome)) => match executed(outcome) {
                        Ok(value) => value,
                        Err(error) => return Err(error),
                    },
                    Err(error) => return Err(forward_error(error)),
                };
                if let Err(error) = put(&mut slots, 3, output) {
                    return Err(error);
                }
                if let Err(error) = evict_timed(runtime, mixed, &mut evict_ns) {
                    return Err(error);
                }
                slots[2] = slots[3].take();
                ("Routing+SparseExperts", Some(layer), 2)
            }
            OperationKind::StreamCombine { layer, .. } => {
                let (streams, coefficients, sublayer) =
                    match (slot(&slots, 0), slot(&slots, 1), slot(&slots, 2)) {
                        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                        _ => {
                            return Err(HarnessError::Forward {
                                reason: "StreamCombine inputs are not live",
                            });
                        }
                    };
                let next = match operate(
                    runtime,
                    index,
                    OperationInput::StreamCombine {
                        execution,
                        streams,
                        coefficients,
                        sublayer,
                    },
                    |r, a| r.execute_stream_scheduler_action(a),
                )
                .and_then(executed)
                {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = put(&mut slots, 3, next) {
                    return Err(error);
                }
                for retired in [sublayer, coefficients, streams] {
                    if let Err(error) = evict_timed(runtime, retired, &mut evict_ns) {
                        return Err(error);
                    }
                }
                slots = [slots[3].take(), None, None, None];
                ("StreamCombine", Some(layer), 1)
            }
            OperationKind::StreamCollapse
            | OperationKind::FinalNormalization
            | OperationKind::LanguageModelHead => {
                let input = match slot(&slots, 0) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let operation_input = OperationInput::Activation {
                    execution,
                    activation: input,
                };
                let (label, result) = match kind {
                    OperationKind::StreamCollapse => (
                        "StreamCollapse",
                        operate(runtime, index, operation_input, |r, a| {
                            r.execute_stream_scheduler_action(a)
                        }),
                    ),
                    OperationKind::FinalNormalization => (
                        "FinalNormalization",
                        operate(runtime, index, operation_input, |r, a| {
                            r.execute_final_normalization_scheduler_action(a)
                        }),
                    ),
                    _ => (
                        "LanguageModelHead",
                        operate(runtime, index, operation_input, |r, a| {
                            r.execute_linear_scheduler_action(a)
                        }),
                    ),
                };
                let output = match result.and_then(executed) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = put(&mut slots, 1, output) {
                    return Err(error);
                }
                if let Err(error) = evict_timed(runtime, input, &mut evict_ns) {
                    return Err(error);
                }
                slots = [slots[1].take(), None, None, None];
                (label, None, 1)
            }
            OperationKind::SparseExperts { .. }
            | OperationKind::Residual { .. }
            | OperationKind::TokenMix { .. }
            | OperationKind::NgramEmbedding { .. }
            | OperationKind::DraftInput => {
                return Err(HarnessError::Forward {
                    reason: "an operation kind outside the hyper-connection plan order",
                });
            }
        };
        timings.push(StepTiming {
            index,
            kind: label,
            layer,
            step_ns: started.elapsed().as_nanos(),
            evict_ns,
        });
        index += advance;
    }
    let logits = match slots[0] {
        Some(value) => value,
        None => {
            return Err(HarnessError::Forward {
                reason: "the walk produced no logits",
            });
        }
    };
    Ok((timings, token.finish(), logits))
}

fn ms(nanoseconds: u128) -> f64 {
    nanoseconds as f64 / 1_000_000.0
}

fn print_timings(timings: &[StepTiming]) {
    for step in timings {
        println!(
            "step index={} kind={} layer={:?} ms={:.3} evict_ms={:.3}",
            step.index,
            step.kind,
            step.layer,
            ms(step.step_ns),
            ms(step.evict_ns)
        );
    }
    let total: u128 = timings.iter().map(|s| s.step_ns).sum();
    let evict: u128 = timings.iter().map(|s| s.evict_ns).sum();
    let mut kinds: BTreeMap<&str, (u32, u128, u128)> = BTreeMap::new();
    for step in timings {
        let entry = kinds.entry(step.kind).or_insert((0, 0, 0));
        entry.0 += 1;
        entry.1 += step.step_ns;
        entry.2 = entry.2.max(step.step_ns);
    }
    let mut rows: Vec<_> = kinds.into_iter().collect();
    rows.sort_by_key(|(_, (_, sum, _))| std::cmp::Reverse(*sum));
    for (kind, (count, sum, max)) in rows {
        println!(
            "kind {kind}: total_ms={:.3} count={count} mean_ms={:.3} max_ms={:.3} share={:.1}%",
            ms(sum),
            ms(sum) / f64::from(count),
            ms(max),
            100.0 * sum as f64 / total as f64
        );
    }
    let mut ranked: Vec<&StepTiming> = timings.iter().collect();
    ranked.sort_by_key(|s| std::cmp::Reverse(s.step_ns));
    for step in ranked.into_iter().take(10) {
        println!(
            "top index={} kind={} layer={:?} ms={:.3}",
            step.index,
            step.kind,
            step.layer,
            ms(step.step_ns)
        );
    }
    println!(
        "stepped sum_ms={:.3} of which activation_eviction_ms={:.3}",
        ms(total),
        ms(evict)
    );
}

fn run_once<B: ForwardBackend>(
    runtime: &mut Runtime<B>,
    label: &str,
    stepped: bool,
) -> Result<u64, HarnessError> {
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(TRACE_ID),
        TokenId::new(INPUT_TOKEN),
        TokenPosition::new(0),
    );
    let started = Instant::now();
    let (logits_id, summary) = if stepped {
        match profile_token(runtime) {
            Ok((timings, summary, logits_id)) => {
                print_timings(&timings);
                (logits_id, summary)
            }
            Err(error) => return Err(error),
        }
    } else {
        let outcome = match runtime.execute_single_token_forward(execution) {
            Ok(value) => value,
            Err(error) => return Err(forward_error(error)),
        };
        (outcome.logits(), outcome.summary().clone())
    };
    let wall = started.elapsed().as_nanos();
    println!(
        "{label}: wall_ms={:.3} preparation_ms={:.3} execution_ms={:.3} synchronization_ms={:.3} h2d_bytes={} storage_hits={}",
        ms(wall),
        ms(summary.preparation_nanoseconds),
        ms(summary.execution_nanoseconds),
        ms(summary.synchronization_nanoseconds),
        summary.h2d_bytes,
        summary.storage_hits
    );
    let logits = match read_logits(runtime, logits_id) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = runtime.evict_activation(logits_id) {
        return Err(forward_error(error));
    }
    Ok(atlas_oracle::summary::fnv1a64(&logits))
}

mod rocm {
    use atlas_backend_rocm::RocmDeviceMemory;

    use super::*;
    use crate::forward::real::selected_device;
    use crate::warm::capacities_for;

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn warm_token_profile_rocm_f32() {
        let (checkpoint, plan) = match load_audited_plan(false) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let capacities = match capacities_for(&plan, 0) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        let (device, _ordinal) = match selected_device() {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        if let Err(error) = available_system_bytes().and_then(|available| {
            check_physical_limits(
                capacities,
                device.total_memory(),
                capacities.host_bytes,
                available,
            )
        }) {
            panic!("{error}");
        }
        let memory = match RocmDeviceMemory::open(device) {
            Ok(value) => value,
            Err(error) => panic!("device unavailable: {error}"),
        };
        let device_capacity = match RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(capacities.device_weight_bytes),
            ActivationStoreCapacity::new(capacities.activation_bytes),
        ) {
            Ok(value) => value,
            Err(_) => panic!("overflow"),
        };
        let mut runtime = match Runtime::new(
            plan,
            checkpoint,
            HostStoreCapacity::new(capacities.host_bytes),
            device_capacity,
            memory,
        ) {
            Ok(value) => value,
            Err(error) => panic!("{}", runtime_failure_reason(&error)),
        };
        let mut fingerprints = Vec::new();
        for (label, stepped) in [
            ("cold (unstepped)", false),
            ("warm unstepped", false),
            ("warm stepped 1", true),
            ("warm stepped 2", true),
        ] {
            match run_once(&mut runtime, label, stepped) {
                Ok(fnv) => fingerprints.push(fnv),
                Err(error) => panic!("{label}: {error}"),
            }
        }
        assert!(fingerprints.iter().all(|f| *f == fingerprints[0]));
    }
}
