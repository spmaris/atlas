//! The capacities of `capacity_requirement` size one token. Here the KV bytes
//! are the sum of the planned cache geometries for the run, the routed weight
//! bytes are a few operations' worth of selections (`EVICTION_ROUTED_OPERATIONS`;
//! eviction frees the rest, one operation's selection is protected while it
//! runs), and the activation bytes gain the compressed layers' extra live set,
//! see `compressed_activation_extra`.

use super::*;

use atlas_runtime::{GenerationOutcome, GenerationRequest, generation_kv_bytes};
use atlas_runtime::{KvCacheStoreCapacity, WeightEvictionPolicy, logits_digest};

/// Two prompt tokens, then `GENERATED` generated tokens, the last selection
/// being made by the last forward. The ratio-4 layers complete their first
/// compression group once position 3 is written and the indexer reads that row
/// from position 4 on, so a run needs at least five forwards to exercise
/// selection among compressed rows; the runs here make six.
const PROMPT: [u64; 2] = [INPUT_TOKEN, 1];
const GENERATED: u64 = 5;
const EVICTION_ROUTED_OPERATIONS: u64 = 4;
const GENERATION_TRACE_ID: u64 = 6002;

/// Rows every KV cache of the run holds: each forward but the last selection's
/// feeds a row, as `Runtime::generate` counts them.
const fn run_rows(generated: u64) -> u64 {
    PROMPT.len() as u64 + generated - 1
}

fn kv_cache_bytes(plan: &ModelPlan, rows: u64) -> Result<u64, HarnessError> {
    match generation_kv_bytes(plan, rows) {
        Ok(bytes) => Ok(bytes),
        Err(_) => Err(HarnessError::CapacityOverflow),
    }
}

/// An upper bound, in bytes, of what a compressed layer keeps live beyond the
/// single-token model of `activation_requirement`, over every compressed layer:
/// the gathered keys `(window + min(visible, top_k or visible)) * head_dim`
/// (bounded here by every visible row), the pooled row and its normalized row
/// (`2 * 2 * head_dim`, the widest overlapped row), and for an indexed layer
/// the indexer query `heads * head_dim`, head weights `heads`, scores
/// `visible` and temporary `max(query, heads)`, plus the indexer's pooled rows.
/// The maximum over the compressed layers, not their sum, since layers run one
/// after another and release what they hold; a per-layer overestimate; the stores account exact
/// bytes and the headroom of `with_headroom` is added on top.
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

/// The largest routed selection of any one operation, in bytes: what eviction
/// must keep resident at once, since only one operation's selection is protected.
fn largest_routed_selection_bytes(plan: &ModelPlan) -> Result<u64, HarnessError> {
    let mut largest = 0_u64;
    for operation in plan.operations() {
        let routed = match operation.routed_weight_groups() {
            Some(value) => value,
            None => continue,
        };
        let mut sizes = Vec::with_capacity(routed.candidates().len());
        for candidate in routed.candidates() {
            match group_stored_bytes(plan, candidate) {
                Ok(value) => sizes.push(value),
                Err(error) => return Err(error),
            }
        }
        match routed_selection_bytes(sizes, routed.max_active()) {
            Ok((bytes, _)) => largest = largest.max(bytes),
            Err(error) => return Err(error),
        }
    }
    Ok(largest)
}

fn generation_capacities(
    plan: &ModelPlan,
    generated: u64,
) -> Result<(Capacities, u64), HarnessError> {
    let forwards = run_rows(generated);
    let mut requirement = match capacity_requirement(plan) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    assert!(requirement.uniform_candidates);
    requirement.routed_selection_bytes = match largest_routed_selection_bytes(plan) {
        Ok(value) => match checked_mul(value, EVICTION_ROUTED_OPERATIONS) {
            Ok(value) => value,
            Err(error) => return Err(error),
        },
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
    let kv = match kv_cache_bytes(plan, run_rows(generated)) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    if let Err(error) = print_capacities(&requirement, &capacities, plan) {
        return Err(error);
    }
    println!(
        "capacity: kv_cache_bytes={kv} for {} rows, {forwards} forwards",
        run_rows(generated)
    );
    Ok((capacities, kv))
}

fn run_generation<B: ForwardBackend>(
    plan: ModelPlan,
    checkpoint: CheckpointIndex,
    (capacities, kv_bytes): (Capacities, u64),
    generated: u64,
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
        Ok(value) => value.with_weight_eviction(WeightEvictionPolicy::LeastRecentlyUsed),
        Err(error) => {
            return Err(HarnessError::RuntimeSetup {
                reason: runtime_failure_reason(&error),
            });
        }
    };
    let request = GenerationRequest::from_prompt(
        ExecutionTraceId::new(GENERATION_TRACE_ID),
        PROMPT.iter().copied().map(TokenId::new).collect(),
        generated,
    )
    .with_logits_digests(true);
    match runtime.generate(request) {
        Ok(outcome) => {
            // Every confirmed upload past the device weight capacity forced a
            // routed group out; the stores never grow past their capacity.
            println!(
                "generation: h2d_bytes={} device_weight_bytes={} checkpoint_bytes={}",
                outcome.h2d_bytes(),
                capacities.device_weight_bytes,
                outcome.checkpoint_bytes()
            );
            assert!(
                outcome.h2d_bytes() > capacities.device_weight_bytes,
                "the run uploaded no more than the device weight capacity, so nothing was evicted"
            );
            Ok(outcome)
        }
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
    generated: u64,
    exact: bool,
) {
    assert_eq!(outcome.steps().len(), generated as usize, "{label} steps");
    assert_eq!(reference.len(), generated as usize, "{label} oracle rows");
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
                Some(logits_digest(&expected.logits)),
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
        let (capacities, kv_bytes) = match generation_capacities(&plan, GENERATED) {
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
            GENERATED,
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
        assert_matches_oracle("cpu", &outcome, &reference, GENERATED, true);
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
        let (capacities, kv_bytes) = match generation_capacities(&plan, GENERATED) {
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
        let outcome =
            match run_generation(plan, checkpoint, (capacities, kv_bytes), GENERATED, memory) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
        println!("rocm generation: tokens={:?}", outcome.tokens());
        let reference = match oracle_positions(&outcome, numerics) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        assert_matches_oracle("rocm", &outcome, &reference, GENERATED, false);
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
