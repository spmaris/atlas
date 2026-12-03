use atlas_runtime::generation_kv_bytes;
use atlas_testkit::deepseek_adapter_fixture as adapter_fixture;

use super::support::ok;
use crate::chat::capacity::{CONTEXT_ROWS, budget, parse_mem_available};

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
    let budget = ok(budget(&plan, 1 << 40, 1 << 40, false));
    assert_eq!(budget.kv_cache_bytes, expected);
}

#[test]
fn memory_other_processes_hold_shrinks_the_device_weight_budget_exactly() {
    let t = adapter_fixture::adapter_tiny(0x5eed_adab);
    let index = t.index();
    let plan = t.plan(&index);
    let total = 24 << 30;
    let used = 1_503_238_553;
    let untouched = ok(budget(&plan, total, 1 << 40, false));
    let shared_card = ok(budget(&plan, total - used, 1 << 40, false));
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
        budget(&plan, 1 << 20, 1 << 40, false),
        Err(crate::error::CliError::NotEnoughMemory {
            what: "device memory",
            ..
        })
    ));
}
