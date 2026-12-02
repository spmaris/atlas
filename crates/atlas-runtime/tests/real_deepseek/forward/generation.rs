use super::*;

use atlas_core::StoredDType;
use atlas_runtime::{GenerationOutcome, GenerationRequest, KvCacheGeometry, KvCacheRole};
use atlas_runtime::{KvCacheStoreCapacity, logits_digest};

const PROMPT: [u64; 2] = [INPUT_TOKEN, 1];
const GENERATED: u64 = 1;
const GENERATION_TRACE_ID: u64 = 6002;

/// Rows every KV cache of the run holds: each forward but the last selection's
/// feeds a row, as `Runtime::generate` counts them.
const fn run_rows() -> u64 {
    PROMPT.len() as u64 + GENERATED - 1
}

fn kv_cache_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, HarnessError> {
    let mut total = 0_u64;
    let mut add = |geometry: KvCacheGeometry| -> Result<(), HarnessError> {
        match geometry.total_bytes() {
            Ok(bytes) => match checked_add(total, bytes) {
                Ok(value) => {
                    total = value;
                    Ok(())
                }
                Err(error) => Err(error),
            },
            Err(_) => Err(HarnessError::CapacityOverflow),
        }
    };
    for operation in plan.operations() {
        let layer = match operation.kind() {
            OperationKind::Attention { layer } => *layer,
            _ => continue,
        };
        match operation.attention() {
            Some(AttentionPlan::DensePrefix(dense)) => {
                if let Err(error) = add(KvCacheGeometry::new(
                    layer,
                    KvCacheRole::KeyAndValuePlanes,
                    rows,
                    dense.heads(),
                    dense.head_dimension(),
                    StoredDType::F32,
                )) {
                    return Err(error);
                }
            }
            Some(AttentionPlan::LatentSink(latent)) => {
                if let Err(error) = add(KvCacheGeometry::new(
                    layer,
                    KvCacheRole::KeyValue,
                    rows,
                    1,
                    latent.head_dimension(),
                    StoredDType::F32,
                )) {
                    return Err(error);
                }
                let compressors = [
                    latent
                        .compressor_only()
                        .map(|(ratio, compressor)| (ratio, vec![compressor])),
                    latent
                        .indexed_compressor()
                        .map(|(ratio, main, index)| (ratio, vec![main, index.compressor()])),
                ];
                for (ratio, geometries) in compressors.into_iter().flatten() {
                    for compressor in geometries {
                        let width = match compressor
                            .head_dim()
                            .checked_mul(u64::from(compressor.coefficient()))
                        {
                            Some(value) => value,
                            None => return Err(HarnessError::CapacityOverflow),
                        };
                        if let Err(error) = add(KvCacheGeometry::new(
                            layer,
                            KvCacheRole::KeyAndValuePlanes,
                            rows,
                            1,
                            width,
                            StoredDType::F32,
                        )) {
                            return Err(error);
                        }
                        let groups = rows / u64::from(ratio);
                        if groups > 0
                            && let Err(error) = add(KvCacheGeometry::new(
                                layer,
                                KvCacheRole::KeyValue,
                                groups,
                                1,
                                compressor.head_dim(),
                                StoredDType::F32,
                            ))
                        {
                            return Err(error);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(total)
}

fn compressed_activation_extra(plan: &ModelPlan, rows: u64) -> Result<u64, HarnessError> {
    let mut extra = 0_u64;
    for operation in plan.operations() {
        let latent = match operation.attention() {
            Some(AttentionPlan::LatentSink(latent)) => latent,
            _ => continue,
        };
        let (ratio, indexer) = match (latent.compressor_only(), latent.indexed_compressor()) {
            (Some((ratio, _)), _) => (ratio, None),
            (None, Some((ratio, _, indexer))) => (ratio, Some(indexer)),
            (None, None) => continue,
        };
        let visible = rows / u64::from(ratio);
        let key = latent.head_dimension();
        let mut floats = match checked_sum(&[latent.window(), visible]) {
            Ok(value) => value * key,
            Err(error) => return Err(error),
        };
        floats = match checked_add(floats, 4 * key) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Some(indexer) = indexer {
            let query = match checked_mul(indexer.heads(), indexer.head_dim()) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let terms = [
                floats,
                query,
                indexer.heads(),
                visible,
                query.max(indexer.heads()),
                4 * indexer.head_dim(),
            ];
            floats = match checked_sum(&terms) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        }
        extra = extra.max(floats);
    }
    checked_mul(extra, F32_BYTES)
}

fn generation_capacities(
    plan: &ModelPlan,
    forwards: u64,
) -> Result<(Capacities, u64), HarnessError> {
    let mut requirement = match capacity_requirement(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    assert!(requirement.uniform_candidates);
    requirement.routed_selection_bytes =
        match checked_mul(requirement.routed_selection_bytes, forwards) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    let extra = match compressed_activation_extra(plan, forwards) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    requirement.activation_bytes = match checked_add(requirement.activation_bytes, extra) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let capacities = match requirement.with_headroom() {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let kv = match kv_cache_bytes(plan, run_rows()) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = print_capacities(&requirement, &capacities, plan) {
        return Err(error);
    }
    println!("capacity: kv_cache_bytes={kv} for {} rows", run_rows());
    Ok((capacities, kv))
}

fn run_generation<B: ForwardBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    (capacities, kv_bytes): (Capacities, u64),
    memory: B,
) -> Result<GenerationOutcome, HarnessError> {
    let device_capacity = match RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(capacities.device_weight_bytes),
        ActivationStoreCapacity::new(capacities.activation_bytes),
    ) {
        Ok(value) => match value.with_kv_caches(KvCacheStoreCapacity::new(kv_bytes)) {
            Ok(value) => value,
            Err(_) => {
                return Err(HarnessError::RuntimeSetup {
                    reason: "runtime device capacity partitions overflow",
                });
            }
        },
        Err(_) => {
            return Err(HarnessError::RuntimeSetup {
                reason: "runtime device capacity partitions overflow",
            });
        }
    };
    let mut runtime = match Runtime::new(
        plan,
        checkpoint,
        HostStoreCapacity::new(capacities.host_bytes),
        device_capacity,
        memory,
    ) {
        Ok(value) => value,
        Err(error) => {
            return Err(HarnessError::RuntimeSetup {
                reason: runtime_failure_reason(&error),
            });
        }
    };
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(GENERATION_TRACE_ID),
        PROMPT.iter().copied().map(TokenId::new).collect(),
        GENERATED,
    );
    match runtime.generate(request) {
        Ok(outcome) => Ok(outcome),
        Err(error) => Err(HarnessError::Forward {
            reason: runtime_failure_reason(&error),
        }),
    }
}

fn oracle_positions(
    outcome: &GenerationOutcome,
    numerics: oracle::config::NumericsMode,
) -> Result<Vec<oracle::model::ForwardOutput>, HarnessError> {
    use oracle::model::load_model_args;
    use oracle::safetensors::Checkpoint;
    use oracle::sequence::{ForwardSequenceOptions, forward_sequence};

    let checkpoint = match Checkpoint::open(&checkpoint_root()) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    let args = match load_model_args(&checkpoint) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    let mut tokens: Vec<u32> = PROMPT.iter().map(|token| *token as u32).collect();
    tokens.extend(
        outcome.tokens()[..outcome.tokens().len() - 1]
            .iter()
            .map(|token| token.value() as u32),
    );
    let sequence = match forward_sequence(
        &checkpoint,
        &args,
        &ForwardSequenceOptions {
            tokens,
            layers: args.n_layers,
            numerics,
            pin_routing: BTreeMap::new(),
        },
    ) {
        Ok(value) => value,
        Err(source) => return Err(HarnessError::Oracle { source }),
    };
    Ok(sequence
        .positions
        .into_iter()
        .skip(PROMPT.len() - 1)
        .collect())
}

fn assert_matches_oracle(
    label: &str,
    outcome: &GenerationOutcome,
    reference: &[oracle::model::ForwardOutput],
    exact: bool,
) {
    assert_eq!(outcome.steps().len(), GENERATED as usize, "{label} steps");
    assert_eq!(reference.len(), GENERATED as usize, "{label} oracle rows");
    for (index, (step, expected)) in outcome.steps().iter().zip(reference).enumerate() {
        let logit = expected.logits[expected.selected_token as usize];
        assert_eq!(
            step.selected_token().value(),
            u64::from(expected.selected_token),
            "{label} step {index} selected token"
        );
        if exact {
            assert_eq!(
                step.selected_logit().to_bits(),
                logit.to_bits(),
                "{label} step {index} selected logit"
            );
            assert_eq!(
                step.logits_digest(),
                logits_digest(&expected.logits),
                "{label} step {index} logits row"
            );
        } else {
            let difference = (f64::from(step.selected_logit()) - f64::from(logit)).abs();
            assert!(
                difference <= LOGIT_TOLERANCE * (1.0 + f64::from(logit.abs())),
                "{label} step {index}: {} vs oracle {logit}",
                step.selected_logit()
            );
        }
    }
}

const LOGIT_TOLERANCE: f64 = 1e-5;

mod cpu_generation {
    use super::*;

    fn run(qat: bool) -> Result<(), HarnessError> {
        let numerics = numerics_of(qat);
        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (capacities, kv_bytes) = match generation_capacities(&plan, run_rows()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let available = match available_system_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let reported_device_bytes = match checked_sum(&[
            capacities.device_weight_bytes,
            capacities.activation_bytes,
            kv_bytes,
        ]) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let system_bytes = match checked_add(capacities.host_bytes, reported_device_bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) =
            check_physical_limits(capacities, reported_device_bytes, system_bytes, available)
        {
            return Err(error);
        }
        let outcome = match run_generation(
            plan,
            checkpoint,
            (capacities, kv_bytes),
            ReferenceDeviceMemory::with_reported_capacity(reported_device_bytes),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        println!("cpu generation: tokens={:?}", outcome.tokens());
        let reference = match oracle_positions(&outcome, numerics) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert_matches_oracle("cpu", &outcome, &reference, true);
        Ok(())
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint; a long CPU run (see the runbook)"]
    fn real_deepseek_cpu_reference_generation_matches_the_oracle() {
        if let Err(error) = run(false) {
            panic!("{error}");
        }
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint; a long CPU run (see the runbook)"]
    fn real_deepseek_qat_cpu_reference_generation_matches_the_upstream_qat_oracle() {
        if let Err(error) = run(true) {
            panic!("{error}");
        }
    }
}

/// ROCm over the real model: the same tokens as the oracle and each selected
/// logit within `LOGIT_TOLERANCE`. A routing flip against the oracle would
/// change which experts run, which this check does not tolerate; the indexer's
/// device scores are not bit-exact and may break a near tie differently.
#[cfg(feature = "rocm")]
mod rocm_generation {
    use atlas_backend_rocm::RocmDeviceMemory;

    use super::*;

    fn run(qat: bool) -> Result<(), HarnessError> {
        let numerics = numerics_of(qat);
        let (checkpoint, plan) = match load_audited_plan(qat) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (capacities, kv_bytes) = match generation_capacities(&plan, run_rows()) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let (device, _ordinal) = match super::real::selected_device() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let available = match available_system_bytes() {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let device_required = match checked_add(capacities.device_weight_bytes, kv_bytes) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if let Err(error) = check_physical_limits(
            Capacities {
                device_weight_bytes: device_required,
                ..capacities
            },
            device.total_memory(),
            capacities.host_bytes,
            available,
        ) {
            return Err(error);
        }
        let memory = match RocmDeviceMemory::open(device) {
            Ok(value) => value,
            Err(source) => return Err(HarnessError::DeviceUnavailable { source }),
        };
        let outcome = match run_generation(plan, checkpoint, (capacities, kv_bytes), memory) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        println!("rocm generation: tokens={:?}", outcome.tokens());
        let reference = match oracle_positions(&outcome, numerics) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert_matches_oracle("rocm", &outcome, &reference, false);
        Ok(())
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_rocm_generation_matches_the_oracle() {
        if let Err(error) = run(false) {
            panic!("{error}");
        }
    }

    #[test]
    #[ignore = "requires the local 149 GiB DeepSeek-V4-Flash checkpoint and ROCm ordinal 0"]
    fn real_deepseek_qat_rocm_generation_matches_the_upstream_qat_oracle() {
        if let Err(error) = run(true) {
            panic!("{error}");
        }
    }
}
