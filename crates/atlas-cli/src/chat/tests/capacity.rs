use atlas_backend::MemoryModel;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{LinearArithmetic, ModelPlan};
use atlas_models::{
    ModelAdapter,
    qwen4::{Qwen4Adapter, Qwen4Config},
};
use atlas_runtime::{
    LARGE_PROMPT_CHUNK_ROWS, PAYLOAD_BUFFER_BYTES, PROMPT_CHUNK_ROWS, generation_kv_bytes,
    generation_state_bytes, host_staging_bytes, qwen4_streams_bytes_with, resident_weight_bytes,
    routed_weight_bytes,
};
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;
use atlas_testkit::qwen4_fixture::{tiny_config_json, write_packed_qwen4_checkpoint};

use super::support::ok;
use crate::chat::capacity::{
    Budget, CONTEXT_ROWS, beside_parking, budget, budget_with, parse_mem_available,
    with_allocation_footprint, with_prompt_chunk,
};
use crate::error::CliError;

const ACTIVATION: u64 = 256 << 20;
const DEVICE_MARGIN: u64 = 1 << 30;
const HOST_MARGIN: u64 = 4 << 30;
/// What a plan that pages its experts leaves free on the host.
const PAGING_HOST_MARGIN: u64 = HOST_MARGIN + PAYLOAD_BUFFER_BYTES;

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
    assert_eq!(total, host_available - PAGING_HOST_MARGIN);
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
    let host_available = PAGING_HOST_MARGIN + staging - 1;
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
        fast_attention_bytes: 0,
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

/// Room for `count` experts and one byte less than the next, counted with
/// allocations of whole 64 KiB.
#[test]
fn a_paging_plan_is_budgeted_by_what_its_allocations_take() {
    fn whole(byte_len: u64) -> u64 {
        byte_len.div_ceil(1 << 16) << 16
    }
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    assert!(plan.pages_experts());
    let given = |device_weight_bytes| Budget {
        host_bytes: 1,
        device_weight_bytes,
        activation_bytes: 2,
        kv_cache_bytes: 3,
        fast_attention_bytes: 0,
        prompt_chunk_rows: PROMPT_CHUNK_ROWS,
    };
    let sized = |bytes, footprint| {
        ok(with_allocation_footprint(
            &plan,
            given(bytes),
            false,
            footprint,
        ))
    };
    // Nothing is lost where the allocator hands out what was asked for.
    let expert = ok(routed_weight_bytes(&plan))
        / plan
            .operations()
            .iter()
            .filter_map(|operation| operation.routed_weight_groups())
            .map(|routed| routed.candidates().len() as u64)
            .sum::<u64>();
    let exact = sized(1 << 30, |bytes| bytes).device_weight_bytes;
    assert!(exact <= 1 << 30 && exact + expert > 1 << 30, "{exact}");
    let rounded = sized(1 << 30, whole);
    assert!(rounded.device_weight_bytes < exact);
    assert_eq!(
        Budget {
            device_weight_bytes: 0,
            ..rounded
        },
        given(0)
    );
    // One more allocation unit never buys less, and a store too small for the
    // fixed weights stays small, so that the runtime refuses it.
    assert!(sized((1 << 30) + (1 << 20), whole).device_weight_bytes >= rounded.device_weight_bytes);
    assert_eq!(sized(1, whole).device_weight_bytes, 1);
}

#[test]
fn packed_experts_keep_their_budget() {
    let plan = packed_plan();
    assert!(!plan.pages_experts());
    let given = ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Split,
    ));
    assert_eq!(given.host_bytes, (1 << 40) - HOST_MARGIN);
    assert_eq!(
        ok(with_allocation_footprint(&plan, given, false, |bytes| 2 * bytes)),
        given
    );
}

#[test]
fn reads_ahead_of_their_use_are_counted_beside_the_store() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let given = ok(budget(
        &plan,
        CONTEXT_ROWS,
        1 << 40,
        1 << 40,
        MemoryModel::Split,
    ));
    assert_eq!(given.host_bytes, (1 << 40) - PAGING_HOST_MARGIN);
}

const PACKED_AVAILABLE: u64 = 62 << 30;
/// The largest parking size `PACKED_AVAILABLE` takes: all but the margin and
/// the 11,536 bytes of staging.
const PACKED_PARKING_LIMIT: u64 = 62_277_014_256;

/// Parking size, host memory left beside it, then the budget.
const PACKED_SPLIT: [(Option<u64>, u64, Budget); 3] = [
    (None, 66_571_993_088, packed_budget(62_277_025_792)),
    (
        Some(24 << 30),
        40_802_189_312,
        packed_budget(36_507_222_016),
    ),
    (
        Some(PACKED_PARKING_LIMIT),
        4_294_978_832,
        packed_budget(11_536),
    ),
];

const fn packed_budget(host_bytes: u64) -> Budget {
    Budget {
        host_bytes,
        device_weight_bytes: 24_423_823_432,
        activation_bytes: 268_435_456,
        kv_cache_bytes: 3_803_064,
        fast_attention_bytes: 0,
        prompt_chunk_rows: 512,
    }
}

fn packed_sized(
    plan: &ModelPlan,
    host_available: u64,
    memory: MemoryModel,
) -> Result<Budget, CliError> {
    budget_with(plan, (CONTEXT_ROWS, true), 24 << 30, host_available, memory)
}

#[test]
fn packed_experts_with_parking_have_these_budgets() {
    let plan = packed_plan();
    for (parking, host, budget) in PACKED_SPLIT {
        assert_eq!(
            ok(beside_parking(&plan, PACKED_AVAILABLE, parking)),
            host,
            "{parking:?}"
        );
        assert_eq!(
            ok(packed_sized(&plan, host, MemoryModel::Split)),
            budget,
            "{parking:?}"
        );
    }
    // Unified: the device draws on what the host has left beside the parking.
    let host = ok(beside_parking(&plan, PACKED_AVAILABLE, Some(46 << 30)));
    assert_eq!(host, 16 << 30);
    assert_eq!(
        ok(packed_sized(&plan, host, MemoryModel::Unified)),
        Budget {
            host_bytes: 11_536,
            device_weight_bytes: 11_538_910_008,
            ..packed_budget(0)
        }
    );
    let host = ok(beside_parking(
        &plan,
        PACKED_AVAILABLE,
        Some(PACKED_PARKING_LIMIT),
    ));
    match packed_sized(&plan, host, MemoryModel::Unified) {
        Err(CliError::NotEnoughMemory {
            what: "device memory",
            available,
            margin,
        }) => assert_eq!((available, margin), (0, 1_345_980_344)),
        other => panic!("expected the device refusal, got {other:?}"),
    }
    match beside_parking(&plan, PACKED_AVAILABLE, Some(PACKED_PARKING_LIMIT + 1)) {
        Err(CliError::ParkingDoesNotFit {
            wanted,
            available,
            reserved,
        }) => assert_eq!(
            (wanted, available, reserved),
            (62_277_014_257, 62_277_014_256, 4_294_978_832)
        ),
        other => panic!("expected the parking refusal, got {other:?}"),
    }
}

#[test]
fn packed_budgets_stay_after_the_allocation_footprint() {
    let plan = packed_plan();
    for (parking, host, budget) in PACKED_SPLIT {
        let sized = ok(packed_sized(&plan, host, MemoryModel::Split));
        let whole = |bytes: u64| bytes.div_ceil(1 << 16) << 16;
        for draft in [false, true] {
            assert_eq!(
                ok(with_allocation_footprint(&plan, sized, draft, whole)),
                budget,
                "{parking:?}"
            );
        }
    }
}

#[test]
fn parking_leaves_a_paging_plan_the_margin_its_budget_takes() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    assert!(plan.pages_experts());
    let staging = ok(host_staging_bytes(&plan));
    let reserved = PAGING_HOST_MARGIN + staging;
    let limit = 24 << 30;
    let host = ok(beside_parking(&plan, reserved + limit, Some(limit)));
    assert_eq!(host, reserved);
    for memory in [MemoryModel::Split, MemoryModel::Unified] {
        let sized = budget_with(&plan, (CONTEXT_ROWS, true), 24 << 30, host, memory);
        match memory {
            MemoryModel::Split => assert_eq!(ok(sized).host_bytes, staging),
            // The device draws on the host, which has nothing left for it.
            MemoryModel::Unified => assert!(matches!(
                sized,
                Err(CliError::NotEnoughMemory {
                    what: "device memory",
                    ..
                })
            )),
        }
    }
    match beside_parking(&plan, reserved + limit - 1, Some(limit)) {
        Err(CliError::ParkingDoesNotFit {
            wanted,
            available,
            reserved: kept,
        }) => assert_eq!((wanted, available, kept), (limit, limit - 1, reserved)),
        other => panic!("expected the parking refusal, got {other:?}"),
    }
}
