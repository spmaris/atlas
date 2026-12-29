//! The budget's share for the scratch of fast attention.

use atlas_backend::{MemoryModel, fast_attention_scratch_bytes};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_models::{
    ModelAdapter,
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_runtime::{generation_state_bytes, qwen4_fast_attention_bytes, routed_weight_bytes};
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_packed_qwen4_checkpoint};

use super::support::ok;
use crate::chat::capacity::{Budget, CONTEXT_ROWS, budget, with_fast_attention};
use crate::error::CliError;

const ACTIVATION: u64 = 256 << 20;
const DEVICE_MARGIN: u64 = 1 << 30;

/// A tiny packed plan whose grouped attention has the shape the fast kernels
/// serve: 16 heads and 2 kv heads of 256.
fn served_plan() -> ModelPlan {
    let mut json = tiny_config_json();
    let text = &mut json["text_config"];
    text["hidden_size"] = serde_json::json!(32);
    text["moe_intermediate_size"] = serde_json::json!(16);
    text["shared_expert_intermediate_size"] = serde_json::json!(16);
    text["num_attention_heads"] = serde_json::json!(16);
    text["head_dim"] = serde_json::json!(256);
    text["rope_parameters"]["partial_rotary_factor"] = serde_json::json!(0.25);
    text["indexer_head_dim"] = serde_json::json!(64);
    let directory = ok(tempfile::tempdir());
    ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    let config: Qwen4Config = ok(serde_json::from_value(json));
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        directory.path().join("model.safetensors.index.json"),
    )));
    ok(Qwen4Adapter.build_plan(&config, &index))
}

fn sized(plan: &ModelPlan, rows: u64, device: u64) -> Budget {
    ok(budget(plan, rows, device, 1 << 40, MemoryModel::Split))
}

#[test]
fn fast_arithmetic_takes_the_scratch_from_the_weight_store() {
    let plan = served_plan();
    for rows in [CONTEXT_ROWS, CONTEXT_ROWS + 1] {
        let scratch = fast_attention_scratch_bytes(rows, 16, 2, 256, 4);
        let Some(scratch) = scratch else {
            panic!("{rows} rows overflow");
        };
        assert_eq!(ok(qwen4_fast_attention_bytes(&plan, rows)), scratch);
        let given = sized(&plan, rows, 1 << 40);
        assert_eq!(given.fast_attention_bytes, 0);
        let precise = with_fast_attention(&plan, rows, given, LinearArithmetic::Precise);
        assert_eq!(ok(precise), given);
        let fast = with_fast_attention(&plan, rows, given, LinearArithmetic::Fast);
        assert_eq!(
            ok(fast),
            Budget {
                device_weight_bytes: given.device_weight_bytes - scratch,
                fast_attention_bytes: scratch,
                ..given
            }
        );
    }
}

#[test]
fn a_context_that_fits_precise_arithmetic_alone_is_refused_in_fast() {
    let plan = served_plan();
    let routed = ok(routed_weight_bytes(&plan));
    let state = ok(generation_state_bytes(&plan, CONTEXT_ROWS));
    let scratch = ok(qwen4_fast_attention_bytes(&plan, CONTEXT_ROWS));
    assert!(scratch > 0);
    let device = ACTIVATION + DEVICE_MARGIN + state + routed;
    let given = sized(&plan, CONTEXT_ROWS, device);
    let sized_in = |given, arithmetic| with_fast_attention(&plan, CONTEXT_ROWS, given, arithmetic);
    assert_eq!(ok(sized_in(given, LinearArithmetic::Precise)), given);
    match sized_in(
        sized(&plan, CONTEXT_ROWS, device + scratch - 1),
        LinearArithmetic::Fast,
    ) {
        Err(CliError::ResidentExpertsDoNotFit {
            required,
            available,
        }) => assert_eq!((required, available), (routed, routed - 1)),
        other => panic!("expected the resident refusal, got {other:?}"),
    }
    let exact = sized(&plan, CONTEXT_ROWS, device + scratch);
    assert_eq!(
        ok(sized_in(exact, LinearArithmetic::Fast)).device_weight_bytes,
        routed
    );
    // Less than the scratch left for the weights at all.
    let short = Budget {
        device_weight_bytes: scratch - 1,
        ..given
    };
    assert!(matches!(
        sized_in(short, LinearArithmetic::Fast),
        Err(CliError::NotEnoughMemory {
            what: "device memory for fast attention",
            ..
        })
    ));
}

#[test]
fn deepseek_budgets_are_the_same_in_both_arithmetics() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    assert_eq!(ok(qwen4_fast_attention_bytes(&plan, 1 << 20)), 0);
    let given = sized(&plan, CONTEXT_ROWS, 1 << 40);
    for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
        let got = with_fast_attention(&plan, CONTEXT_ROWS, given, arithmetic);
        assert_eq!(ok(got), given);
    }
}
