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
