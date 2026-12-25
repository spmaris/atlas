use std::path::Path;

use atlas_backend::DeviceMemoryBackend;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::CheckpointIndex;
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
    deepseek_v41::{DeepSeekV41Adapter, DeepSeekV41Config, is_excluded_tensor},
    qwen4::{
        Qwen4Adapter, Qwen4Config, Qwen4DenseInt8, Qwen4ExpertFormat, weight_summary_with_int8,
    },
    synthetic::{SyntheticMoeAdapter, SyntheticMoeConfig},
};
use atlas_runtime::{HostStoreCapacity, Runtime, RuntimeDeviceCapacity};

use crate::{
    cli::{self, ModelChoice},
    error::CliError,
    gguf_model::{self, ModelFiles},
};

pub(crate) fn run(
    files: ModelFiles<'_>,
    model: ModelChoice,
    config_path: Option<&Path>,
) -> Result<(), CliError> {
    let path = files.checkpoint;
    if !(matches!(model, ModelChoice::DeepseekV41) && gguf_model::is_gguf(path)) {
        match files.without_tables() {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
    }
    match model {
        ModelChoice::Synthetic => {
            let index = match cli::open_checkpoint(path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let config = match config_path {
                Some(path) => match cli::read_config::<SyntheticMoeConfig>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => SyntheticMoeConfig::tiny(),
            };
            let plan = match SyntheticMoeAdapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            emit_runtime(inspection_runtime(plan, index))
        }
        ModelChoice::Qwen4 => {
            let config = match config_path {
                Some(path) => match cli::read_config::<Qwen4Config>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => return Err(CliError::MissingQwen4Config),
            };
            let index = match cli::open_checkpoint(path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = match Qwen4Adapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            let int8 = match Qwen4DenseInt8::detect(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            if let Err(error) = emit_runtime(inspection_runtime(plan, index)) {
                return Err(error);
            }
            emit_qwen4_capacity(&config, path, &int8)
        }
        ModelChoice::Deepseek if gguf_model::is_gguf(path) => {
            match gguf_model::load_deepseek_v4(path, config_path) {
                Ok((index, plan)) => emit_runtime(inspection_runtime(plan, index)),
                Err(error) => Err(error),
            }
        }
        ModelChoice::Deepseek => {
            let config = match config_path {
                Some(path) => match cli::read_config::<DeepSeekV4FlashConfig>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => return Err(CliError::MissingDeepSeekConfig),
            };
            let index = match cli::open_checkpoint(path) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = match DeepSeekV4FlashAdapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            emit_runtime(inspection_runtime(plan, index))
        }
        ModelChoice::DeepseekV41 if gguf_model::is_gguf(path) => {
            match gguf_model::load_deepseek_v41(files, config_path) {
                Ok((_, index, plan)) => emit_runtime(inspection_runtime(plan, index)),
                Err(error) => Err(error),
            }
        }
        ModelChoice::DeepseekV41 => {
            let config = match config_path {
                Some(path) => match cli::read_config::<DeepSeekV41Config>(path) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                },
                None => return Err(CliError::MissingDeepSeekConfig),
            };
            let index = match cli::open_checkpoint_with_absent(path, is_excluded_tensor) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            let plan = match DeepSeekV41Adapter.build_plan(&config, &index) {
                Ok(value) => value,
                Err(source) => return Err(CliError::Model(source)),
            };
            emit_runtime(inspection_runtime(plan, index))
        }
    }
}

/// Both tiers are given zero capacity and memory is the explicitly
/// non-physical reference backend, so inspecting a plan can never allocate
/// device memory or read a payload.
pub(crate) fn inspection_runtime(
    plan: atlas_core::ModelPlan,
    index: CheckpointIndex,
) -> Result<Runtime<ReferenceDeviceMemory>, atlas_runtime::RuntimeError> {
    let device_capacity = RuntimeDeviceCapacity::zero();
    Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(0),
        device_capacity,
        ReferenceDeviceMemory::new(),
    )
}

fn emit_runtime<B: DeviceMemoryBackend>(
    result: Result<Runtime<B>, atlas_runtime::RuntimeError>,
) -> Result<(), CliError> {
    let runtime = match result {
        Ok(value) => value,
        Err(source) => return Err(CliError::Runtime(source)),
    };
    let mut routed_operations = 0_usize;
    let mut routed_candidates = 0_usize;
    let mut max_active_total = 0_usize;
    let mut uniform_top_k = None;
    let mut top_k_varies = false;
    for operation in runtime.plan().operations() {
        if let Some(routed) = operation.routed_weight_groups() {
            routed_operations += 1;
            routed_candidates += routed.candidates().len();
            max_active_total += routed.max_active();
            match uniform_top_k {
                None => uniform_top_k = Some(routed.max_active()),
                Some(value) if value != routed.max_active() => top_k_varies = true,
                Some(_) => {}
            }
        }
    }
    let top_k_diagnostic = if top_k_varies {
        "varied".to_owned()
    } else {
        match uniform_top_k {
            Some(value) => value.to_string(),
            None => "none".to_owned(),
        }
    };
    let excluded_tensors: usize = runtime
        .plan()
        .exclusions()
        .iter()
        .map(atlas_core_exclusion_count)
        .sum();
    let exclusions = if runtime.plan().exclusions().is_empty() {
        "none".to_owned()
    } else {
        runtime
            .plan()
            .exclusions()
            .iter()
            .map(|exclusion| {
                format!(
                    "{}:{}:{}",
                    exclusion.namespace_prefix(),
                    exclusion.tensor_count(),
                    exclusion_reason_name(exclusion.reason())
                )
            })
            .collect::<Vec<_>>()
            .join(",")
    };
    cli::emit_line(&format!(
        "plan={} tensors={} groups={} operations={} routed_operations={} routed_candidates={} routed_top_k={} max_active_total={} excluded_tensors={} exclusions={}",
        runtime.plan().name(),
        runtime.plan().tensors().count(),
        runtime.plan().weight_groups().count(),
        runtime.plan().operations().len(),
        routed_operations,
        routed_candidates,
        top_k_diagnostic,
        max_active_total,
        excluded_tensors,
        exclusions,
    ))
}

const fn atlas_core_exclusion_count(exclusion: &atlas_core::PlanExclusion) -> usize {
    exclusion.tensor_count()
}

const fn exclusion_reason_name(reason: atlas_core::PlanExclusionReason) -> &'static str {
    match reason {
        atlas_core::PlanExclusionReason::UnsupportedExecutionScope => "unsupported-execution-scope",
    }
}

/// Byte totals the capacity planner of a Qwen4 chat will start from.
fn emit_qwen4_capacity(
    config: &Qwen4Config,
    root: &Path,
    int8: &Qwen4DenseInt8,
) -> Result<(), CliError> {
    let format = match Qwen4ExpertFormat::detect(root) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Model(source)),
    };
    let summary = match weight_summary_with_int8(config, format, int8) {
        Ok(value) => value,
        Err(source) => return Err(CliError::Model(source)),
    };
    cli::emit_line(&format!(
        "capacity always_resident_bytes={} expert_group_bytes={} expert_group_count={} expert_total_bytes={} ngram_table_bytes={}",
        summary.always_resident_bytes,
        summary.expert_group_bytes,
        summary.expert_group_count,
        summary.expert_total_bytes,
        summary.ngram_table_bytes,
    ))
}
