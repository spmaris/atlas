use atlas_backend::MemoryModel;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_models::{
    ModelAdapter,
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_runtime::{
    LARGE_PROMPT_CHUNK_ROWS, PROMPT_CHUNK_ROWS, generation_kv_bytes, generation_state_bytes,
    host_staging_bytes, qwen4_streams_bytes_with, resident_weight_bytes, routed_weight_bytes,
};
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_packed_qwen4_checkpoint};

use super::support::ok;
use crate::chat::capacity::{
    Budget, CONTEXT_ROWS, beside_parking, budget, parse_mem_available, with_prompt_chunk,
};
use crate::error::CliError;

const ACTIVATION: u64 = 256 << 20;
const DEVICE_MARGIN: u64 = 1 << 30;
const HOST_MARGIN: u64 = 4 << 30;

#[test]
fn mem_available_is_read_in_bytes() {
    let text = "MemTotal:       32768000 kB\nMemAvailable:   16384000 kB\n";
    assert_eq!(parse_mem_available(text), Some(16_384_000 * 1024));
}

#[test]
fn text_without_mem_available_gives_none() {
    assert_eq!(parse_mem_available("MemTotal: 1 kB\n"), None);
    assert_eq!(parse_mem_available("MemAvailable: lots\n"), None);
    assert_eq!(parse_mem_available(""), None);
}

#[test]
fn the_kv_budget_covers_compressed_and_indexed_layers() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let expected = ok(generation_kv_bytes(&plan, CONTEXT_ROWS));
    let windows_only = 16 * CONTEXT_ROWS * ok(u64::try_from(t.args.head_dim));
    assert!(expected > windows_only);
    let budget = ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Split,
    ));
    assert_eq!(budget.kv_cache_bytes, expected);
}

#[test]
fn memory_other_processes_hold_shrinks_the_device_weight_budget_exactly() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let total = 24 << 30;
    let used = 1_503_238_553;
    let untouched = ok(budget(
        &plan,
        CONTEXT_ROWS,
        total,
        1 << 40,
        MemoryModel::Split,
    ));
    let shared_card = ok(budget(
        &plan,
        CONTEXT_ROWS,
        total - used,
        1 << 40,
        MemoryModel::Split,
    ));
    assert_eq!(
        untouched.device_weight_bytes - shared_card.device_weight_bytes,
        used
    );
    assert_eq!(untouched.host_bytes, shared_card.host_bytes);
    assert_eq!(untouched.kv_cache_bytes, shared_card.kv_cache_bytes);
}

#[test]
fn a_device_left_too_small_by_other_processes_is_refused() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    assert!(matches!(
        budget(&plan, CONTEXT_ROWS, 1 << 20, 1 << 40, MemoryModel::Split),
        Err(crate::error::CliError::NotEnoughMemory {
            what: "device memory",
            ..
        })
    ));
}

#[test]
fn unified_memory_sizes_the_host_store_to_the_staging_bytes() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let staging = ok(host_staging_bytes(&plan));
    let got = ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Unified,
    ));
    assert_eq!(got.host_bytes, staging);
}

#[test]
fn unified_memory_never_budgets_more_than_the_host_has() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let host_available = 16 << 30;
    let got = ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        host_available,
        MemoryModel::Unified,
    ));
    let total = got.host_bytes
        + got.device_weight_bytes
        + got.activation_bytes
        + got.kv_cache_bytes
        + DEVICE_MARGIN;
    assert_eq!(total, host_available - HOST_MARGIN);
    assert_eq!(got.activation_bytes, ACTIVATION);
}

#[test]
fn unified_memory_still_caps_the_device_side_by_what_the_device_has_free() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let device_free = 3 << 30;
    let got = ok(budget(
        &plan,
        CONTEXT_ROWS,
        device_free,
        1 << 40,
        MemoryModel::Unified,
    ));
    assert_eq!(
        got.device_weight_bytes + got.activation_bytes + got.kv_cache_bytes + DEVICE_MARGIN,
        device_free
    );
}

#[test]
fn unified_memory_too_small_for_the_staging_area_is_refused() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let staging = ok(host_staging_bytes(&plan));
    assert!(staging > 0);
    let host_available = HOST_MARGIN + staging - 1;
    assert!(matches!(
        budget(
            &plan,
            CONTEXT_ROWS,
            1 << 40,
            host_available,
            MemoryModel::Unified
        ),
        Err(crate::error::CliError::NotEnoughMemory {
            what: "host memory",
            ..
        })
    ));
}

/// The plan of a tiny checkpoint with packed experts.
fn packed_plan() -> ModelPlan {
    let mut json = tiny_config_json();
    json["text_config"]["hidden_size"] = serde_json::json!(32);
    json["text_config"]["moe_intermediate_size"] = serde_json::json!(16);
    json["text_config"]["shared_expert_intermediate_size"] = serde_json::json!(16);
    let directory = ok(tempfile::tempdir());
    ok(write_packed_qwen4_checkpoint(directory.path(), &json));
    let config: Qwen4Config = ok(serde_json::from_value(json));
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        directory.path().join("model.safetensors.index.json"),
    )));
    ok(Qwen4Adapter.build_plan(&config, &index))
}

#[test]
fn large_prompt_chunks_take_their_memory_from_the_weight_store_only_when_it_has_it() {
    let plan = packed_plan();
    let (rows, streams) = (2048, 4);
    let bytes = |chunk| ok(qwen4_streams_bytes_with(&plan, streams, rows, chunk));
    let extra = bytes(LARGE_PROMPT_CHUNK_ROWS) - bytes(PROMPT_CHUNK_ROWS);
    assert!(extra > 0);
    let weights = ok(resident_weight_bytes(&plan, false));
    assert!(weights > ok(routed_weight_bytes(&plan)));
    let base = |device_weight_bytes| Budget {
        host_bytes: 1,
        device_weight_bytes,
        activation_bytes: 2,
        kv_cache_bytes: 3,
        prompt_chunk_rows: PROMPT_CHUNK_ROWS,
    };
    let sized = |budget, arithmetic| {
        let sizes = (rows, streams);
        ok(with_prompt_chunk(&plan, sizes, budget, arithmetic, false))
    };
    let fits = base(weights + extra);
    let large = Budget {
        device_weight_bytes: weights,
        kv_cache_bytes: 3 + extra,
        prompt_chunk_rows: LARGE_PROMPT_CHUNK_ROWS,
        ..fits
    };
    assert_eq!(sized(fits, LinearArithmetic::Fast), large);
    assert_eq!(sized(fits, LinearArithmetic::Precise), fits);
    let short = base(weights + extra - 1);
    assert_eq!(sized(short, LinearArithmetic::Fast), short);
}

#[test]
fn a_packed_plan_whose_experts_do_not_all_fit_the_device_is_refused() {
    let plan = packed_plan();
    let routed = ok(routed_weight_bytes(&plan));
    let reserved = ACTIVATION + DEVICE_MARGIN + ok(generation_state_bytes(&plan, CONTEXT_ROWS));
    let fits = ok(budget(
        &plan,
        CONTEXT_ROWS,
        reserved + routed,
        1 << 40,
        MemoryModel::Split,
    ));
    assert_eq!(fits.device_weight_bytes, routed);
    match budget(
        &plan,
        CONTEXT_ROWS,
        reserved + routed - 1,
        1 << 40,
        MemoryModel::Split,
    ) {
        Err(crate::error::CliError::ResidentExpertsDoNotFit {
            required,
            available,
        }) => assert_eq!((required, available), (routed, routed - 1)),
        other => panic!("expected the resident refusal, got {other:?}"),
    }
    let rows = 1 << 20;
    let state = ok(generation_state_bytes(&plan, rows));
    match budget(&plan, rows, reserved, 1 << 40, MemoryModel::Split) {
        Err(crate::error::CliError::ContextDoesNotFit {
            rows: got,
            state_bytes,
            ..
        }) => assert_eq!((got, state_bytes), (rows, state)),
        other => panic!("expected the context refusal, got {other:?}"),
    }
}

#[test]
fn parked_conversations_leave_the_margin_and_the_staging_free() {
    let plan = packed_plan();
    let reserved = HOST_MARGIN + ok(host_staging_bytes(&plan));
    let limit = 24 << 30;
    assert_eq!(
        ok(beside_parking(&plan, reserved + limit, Some(limit))),
        reserved
    );
    match beside_parking(&plan, reserved + limit - 1, Some(limit)) {
        Err(CliError::ParkingDoesNotFit {
            wanted,
            available,
            reserved: kept,
        }) => assert_eq!((wanted, available, kept), (limit, limit - 1, reserved)),
        other => panic!("expected the parking refusal, got {other:?}"),
    }
    assert!(beside_parking(&plan, 0, Some(1)).is_err());
}

#[test]
fn without_parking_the_budget_does_not_change() {
    let plan = packed_plan();
    for available in [0, HOST_MARGIN, 62 << 30] {
        assert_eq!(ok(beside_parking(&plan, available, None)), available);
    }
}

#[test]
fn parking_takes_host_memory_from_the_weight_store_only() {
    let plan = packed_plan();
    let sized = |parking| {
        let host = ok(beside_parking(&plan, 62 << 30, parking));
        ok(budget(
            &plan,
            CONTEXT_ROWS,
            24 << 30,
            host,
            MemoryModel::Split,
        ))
    };
    let (off, on) = (sized(None), sized(Some(24 << 30)));
    assert_eq!(on.host_bytes + (24 << 30), off.host_bytes);
    assert_eq!(
        Budget {
            host_bytes: off.host_bytes,
            ..on
        },
        off
    );
}
