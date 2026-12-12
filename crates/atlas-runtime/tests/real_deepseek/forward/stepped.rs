use atlas_core::ActivationId;
use atlas_runtime::{OperationInput, SchedulerAction, SchedulerActionOutcome, TokenExecution};

use super::stepped_slots::{
    check_routed_operation, executed, forward_error, put, site_label, slot,
};
use super::*;

pub(super) struct SteppedEvidence {
    pub(super) layers: Vec<usize>,
    pub(super) logits: Vec<f32>,
    pub(super) stages: BTreeMap<String, Vec<f32>>,
    pub(super) routed_experts: BTreeMap<u32, Vec<u32>>,
    pub(super) ranked: BTreeMap<u32, Vec<RankedExpert>>,
    pub(super) summary: TokenSummary,
    /// Bytes of the non-routed groups this walk staged itself. The runtime
    /// records preparation into the `TokenSummary` only inside its private
    /// driver and the routing step, so these are invisible to `summary`.
    pub(super) direct_host_bytes: u64,
    pub(super) direct_device_bytes: u64,
    pub(super) direct_groups: usize,
}

pub(super) struct RankedExpert {
    pub(super) expert: u32,
    pub(super) raw_score: f32,
    pub(super) weight: Option<f32>,
}

struct Walk<B: ForwardBackend> {
    runtime: Runtime<B>,
    layers: Vec<usize>,
    stages: BTreeMap<String, Vec<f32>>,
    direct_host_bytes: u64,
    direct_device_bytes: u64,
    direct_groups: usize,
}

impl<B: ForwardBackend> Walk<B> {
    fn capture(
        &mut self,
        layer: Option<u32>,
        name: String,
        id: ActivationId,
    ) -> Result<(), HarnessError> {
        if let Some(layer) = layer
            && !self.layers.contains(&(layer as usize))
        {
            return Ok(());
        }
        let values = match read_logits(&self.runtime, id) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        self.stages.insert(name, values);
        Ok(())
    }

    fn evict(&mut self, id: ActivationId) -> Result<(), HarnessError> {
        match self.runtime.evict_activation(id) {
            Ok(_) => Ok(()),
            Err(error) => Err(forward_error(error)),
        }
    }

    fn operate(
        &mut self,
        index: usize,
        input: OperationInput,
        execute: impl Fn(
            &mut Runtime<B>,
            SchedulerAction,
        ) -> Result<SchedulerActionOutcome, RuntimeError>,
    ) -> Result<SchedulerActionOutcome, HarnessError> {
        let actions = match self.runtime.next_actions(index, Some(input), None) {
            Ok(value) => value,
            Err(error) => return Err(forward_error(error)),
        };
        let mut outcome = None;
        for action in actions {
            match action {
                SchedulerAction::EnsureHost { .. } | SchedulerAction::EnsureDevice { .. } => {
                    let staged = match self.runtime.execute_scheduler_action(action) {
                        Ok(value) => value,
                        Err(error) => return Err(forward_error(error)),
                    };
                    match staged {
                        SchedulerActionOutcome::HostLoaded { group, bytes } => {
                            if let Err(error) = self.check_group_bytes(group, bytes) {
                                return Err(error);
                            }
                            self.direct_host_bytes += bytes;
                            self.direct_groups += 1;
                        }
                        SchedulerActionOutcome::DeviceLoaded { group, bytes } => {
                            if let Err(error) = self.check_group_bytes(group, bytes) {
                                return Err(error);
                            }
                            self.direct_device_bytes += bytes;
                        }
                        SchedulerActionOutcome::HostCacheHit { .. }
                        | SchedulerActionOutcome::DeviceCacheHit { .. } => {}
                        _ => {
                            return Err(HarnessError::Forward {
                                reason: "a staging action returned an execution outcome",
                            });
                        }
                    }
                }
                SchedulerAction::Execute { .. } => {
                    match execute(&mut self.runtime, action) {
                        Ok(value) => outcome = Some(value),
                        Err(error) => return Err(forward_error(error)),
                    };
                }
                _ => {
                    return Err(HarnessError::Forward {
                        reason: "an unexpected scheduler action for a non-routed operation",
                    });
                }
            }
        }
        match outcome {
            Some(value) => Ok(value),
            None => Err(HarnessError::Forward {
                reason: "an operation produced no execute action",
            }),
        }
    }

    fn check_group_bytes(
        &self,
        group: atlas_core::WeightGroupId,
        bytes: u64,
    ) -> Result<(), HarnessError> {
        match group_stored_bytes(self.runtime.plan(), group) {
            Ok(expected) if expected == bytes => Ok(()),
            Ok(_) => Err(HarnessError::Forward {
                reason: "a staged group's bytes differ from the plan's stored bytes",
            }),
            Err(error) => Err(error),
        }
    }
}

pub(super) fn run_stepped<B: ForwardBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    capacities: Capacities,
    memory: B,
    layers: &[usize],
) -> Result<SteppedEvidence, HarnessError> {
    let device_capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(capacities.device_weight_bytes),
        ActivationStoreCapacity::new(capacities.activation_bytes),
    ) {
        Ok(value) => value,
        Err(_) => {
            return Err(HarnessError::RuntimeSetup {
                reason: "runtime device capacity partitions overflow",
            });
        }
    };
    let runtime = match Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(capacities.host_bytes),
        device_capacity,
        memory,
    ) {
        Ok(value) => value,
        Err(error) => return Err(forward_error(error)),
    };
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(TRACE_ID),
        TokenId::new(INPUT_TOKEN),
        TokenPosition::new(0),
    );
    let mut walk = Walk {
        runtime,
        layers: layers.to_vec(),
        stages: BTreeMap::new(),
        direct_host_bytes: 0,
        direct_device_bytes: 0,
        direct_groups: 0,
    };
    let mut token = TokenExecution::new(execution);
    let mut routed_experts: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut ranked: BTreeMap<u32, Vec<RankedExpert>> = BTreeMap::new();
    let mut slots: [Option<ActivationId>; 4] = [None; 4];
    let operation_count = walk.runtime.plan().operations().len();
    let mut index = 0_usize;
    while index < operation_count {
        let kind = match walk.runtime.plan().operations().get(index) {
            Some(operation) => operation.kind().clone(),
            None => {
                return Err(HarnessError::Forward {
                    reason: "operation index outside the plan",
                });
            }
        };
        match kind {
            OperationKind::Embedding => {
                let outcome = match walk.operate(
                    index,
                    OperationInput::Token { execution },
                    |runtime, action| runtime.execute_embedding_scheduler_action(action),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let output = match executed(outcome) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = walk.capture(None, "embed".to_owned(), output) {
                    return Err(error);
                }
                if let Err(error) = put(&mut slots, 0, output) {
                    return Err(error);
                }
                index += 1;
            }
            OperationKind::StreamMix { layer, site } => {
                let streams = match slot(&slots, 0) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let outcome = match walk.operate(
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: streams,
                    },
                    |runtime, action| runtime.execute_stream_scheduler_action(action),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                match outcome {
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
                        if let Err(error) = walk.capture(
                            Some(layer),
                            format!("layer_{layer}_{}_norm", site_label(site)),
                            mixed,
                        ) {
                            return Err(error);
                        }
                    }
                    _ => {
                        return Err(HarnessError::Forward {
                            reason: "StreamMix did not publish the mixed row",
                        });
                    }
                }
                index += 1;
            }
            OperationKind::Attention { layer } => {
                let mixed = match slot(&slots, 2) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let outcome = match walk.operate(
                    index,
                    OperationInput::Activation {
                        execution,
                        activation: mixed,
                    },
                    |runtime, action| runtime.execute_attention_scheduler_action(action),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let output = match executed(outcome) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) =
                    walk.capture(Some(layer), format!("layer_{layer}_attn_out"), output)
                {
                    return Err(error);
                }
                // Output into the spare slot, then the mixed row is retired (`forward_plan.rs:105-110`).
                if let Err(error) = put(&mut slots, 3, output) {
                    return Err(error);
                }
                if let Err(error) = walk.evict(mixed) {
                    return Err(error);
                }
                slots[2] = slots[3].take();
                index += 1;
            }
            OperationKind::Routing { layer } => {
                let mixed = match slot(&slots, 2) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = check_routed_operation(walk.runtime.plan(), index, layer) {
                    return Err(error);
                }
                let (decision, outcome) =
                    match token.route_and_execute(&mut walk.runtime, index, index + 1, mixed) {
                        Ok(value) => value,
                        Err(error) => return Err(forward_error(error)),
                    };
                let mut experts = Vec::new();
                let mut ranking = Vec::new();
                for selection in decision.selections() {
                    match walk
                        .runtime
                        .plan()
                        .weight_group(selection.group())
                        .map(|g| g.kind())
                    {
                        Some(WeightGroupKind::Expert { layer: l, expert }) if *l == layer => {
                            experts.push(*expert);
                            ranking.push(RankedExpert {
                                expert: *expert,
                                raw_score: selection.raw_score(),
                                weight: selection.normalized_weight(),
                            });
                        }
                        _ => {
                            return Err(HarnessError::Forward {
                                reason: "a routing decision selected a non-expert group",
                            });
                        }
                    }
                }
                experts.sort_unstable();
                routed_experts.insert(layer, experts);
                ranked.insert(layer, ranking);
                let output = match executed(outcome) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) =
                    walk.capture(Some(layer), format!("layer_{layer}_ffn_out"), output)
                {
                    return Err(error);
                }
                if let Err(error) = put(&mut slots, 3, output) {
                    return Err(error);
                }
                if let Err(error) = walk.evict(mixed) {
                    return Err(error);
                }
                slots[2] = slots[3].take();
                index += 2;
            }
            OperationKind::StreamCombine { layer, site } => {
                let (streams, coefficients, sublayer) =
                    match (slot(&slots, 0), slot(&slots, 1), slot(&slots, 2)) {
                        (Ok(a), Ok(b), Ok(c)) => (a, b, c),
                        _ => {
                            return Err(HarnessError::Forward {
                                reason: "StreamCombine inputs are not live",
                            });
                        }
                    };
                let outcome = match walk.operate(
                    index,
                    OperationInput::StreamCombine {
                        execution,
                        streams,
                        coefficients,
                        sublayer,
                    },
                    |runtime, action| runtime.execute_stream_scheduler_action(action),
                ) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let next = match executed(outcome) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                if let Err(error) = walk.capture(
                    Some(layer),
                    format!("layer_{layer}_hc_{}_post", site_label(site)),
                    next,
                ) {
                    return Err(error);
                }
                if let Err(error) = put(&mut slots, 3, next) {
                    return Err(error);
                }
                for retired in [sublayer, coefficients, streams] {
                    if let Err(error) = walk.evict(retired) {
                        return Err(error);
                    }
                }
                slots = [slots[3].take(), None, None, None];
                index += 1;
            }
            OperationKind::TokenMix { .. }
            | OperationKind::NgramEmbedding { .. }
            | OperationKind::DraftInput => {
                return Err(HarnessError::Forward {
                    reason: "token-mix and n-gram operations are not executable",
                });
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
                let (name, outcome) = match kind {
                    OperationKind::StreamCollapse => (
                        "hc_head",
                        walk.operate(index, operation_input, |runtime, action| {
                            runtime.execute_stream_scheduler_action(action)
                        }),
                    ),
                    OperationKind::FinalNormalization => (
                        "final_norm",
                        walk.operate(index, operation_input, |runtime, action| {
                            runtime.execute_final_normalization_scheduler_action(action)
                        }),
                    ),
                    _ => (
                        "logits",
                        walk.operate(index, operation_input, |runtime, action| {
                            runtime.execute_linear_scheduler_action(action)
                        }),
                    ),
                };
                let output = match outcome {
                    Ok(value) => match executed(value) {
                        Ok(id) => id,
                        Err(error) => return Err(error),
                    },
                    Err(error) => return Err(error),
                };
                if let Err(error) = walk.capture(None, name.to_owned(), output) {
                    return Err(error);
                }
                if let Err(error) = put(&mut slots, 1, output) {
                    return Err(error);
                }
                if let Err(error) = walk.evict(input) {
                    return Err(error);
                }
                slots = [slots[1].take(), None, None, None];
                index += 1;
            }
            OperationKind::SparseExperts { .. } | OperationKind::Residual { .. } => {
                return Err(HarnessError::Forward {
                    reason: "an operation kind outside the hyper-connection plan order",
                });
            }
        }
    }
    let summary = token.finish();
    let logits = match walk.stages.get("logits") {
        Some(value) => value.clone(),
        None => {
            return Err(HarnessError::Forward {
                reason: "the walk produced no logits",
            });
        }
    };
    Ok(SteppedEvidence {
        layers: layers.to_vec(),
        logits,
        stages: walk.stages,
        routed_experts,
        ranked,
        summary,
        direct_host_bytes: walk.direct_host_bytes,
        direct_device_bytes: walk.direct_device_bytes,
        direct_groups: walk.direct_groups,
    })
}
