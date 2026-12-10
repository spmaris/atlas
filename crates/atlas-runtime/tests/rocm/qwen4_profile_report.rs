//! Compact tables for the Qwen4 ROCm profile test.

use std::collections::HashMap;
use std::time::Duration;

use atlas_backend_rocm::ProfileEntry;
use atlas_runtime::TokenSummary;

pub struct Row {
    pub wall: Duration,
    pub summary: Option<TokenSummary>,
    pub entries: Vec<ProfileEntry>,
}

pub fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

fn nanos(value: u128) -> f64 {
    value as f64 / 1e6
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0_u32), |(sum, count), v| (sum + v, count + 1));
    if count == 0 {
        0.0
    } else {
        sum / f64::from(count)
    }
}

/// Per-token wall time and, where the driver records it, the weight movement.
pub fn print_tokens(label: &str, rows: &[Row]) {
    println!("== {label}");
    println!(
        "tok  wall_ms  ens_ms  read  wait  alloc   h2d  evict |  V   R   S | evD evH | ckptMiB h2dMiB"
    );
    for (index, row) in rows.iter().enumerate() {
        match &row.summary {
            Some(s) => println!(
                "{index:>3} {:>8.0} {:>7.0} {:>5.0} {:>5.0} {:>6.0} {:>5.0} {:>6.0} | {:>2} {:>3} {:>3} | {:>3} {:>3} | {:>7.0} {:>6.0}",
                ms(row.wall),
                nanos(s.preparation_nanoseconds),
                nanos(s.payload_read_nanoseconds),
                nanos(s.payload_wait_nanoseconds),
                nanos(s.payload_allocation_nanoseconds + s.device_allocation_nanoseconds),
                nanos(s.h2d_copy_nanoseconds),
                nanos(s.eviction_nanoseconds),
                s.vram_hits,
                s.ram_hits,
                s.storage_hits,
                s.device_evictions,
                s.host_evictions,
                mib(s.checkpoint_bytes),
                mib(s.h2d_bytes),
            ),
            None => println!(
                "{index:>3} {:>8.0}   (prompt token, no step record)",
                ms(row.wall)
            ),
        }
    }
    let steady = &rows[1.min(rows.len())..];
    println!(
        "first token wall {:.0} ms; mean of tokens 1..{} wall {:.0} ms",
        rows.first().map_or(0.0, |r| ms(r.wall)),
        rows.len().saturating_sub(1),
        mean(steady.iter().map(|r| ms(r.wall)))
    );
    let steps: Vec<&TokenSummary> = steady.iter().filter_map(|r| r.summary.as_ref()).collect();
    if !steps.is_empty() {
        println!(
            "mean over {} recorded steps: ensure {:.0} ms read {:.0} wait {:.0} alloc {:.0} h2d {:.0} evict {:.0}; V {:.1} R {:.1} S {:.1}",
            steps.len(),
            mean(steps.iter().map(|s| nanos(s.preparation_nanoseconds))),
            mean(steps.iter().map(|s| nanos(s.payload_read_nanoseconds))),
            mean(steps.iter().map(|s| nanos(s.payload_wait_nanoseconds))),
            mean(steps.iter().map(|s| nanos(
                s.payload_allocation_nanoseconds + s.device_allocation_nanoseconds
            ))),
            mean(steps.iter().map(|s| nanos(s.h2d_copy_nanoseconds))),
            mean(steps.iter().map(|s| nanos(s.eviction_nanoseconds))),
            mean(steps.iter().map(|s| s.vram_hits as f64)),
            mean(steps.iter().map(|s| s.ram_hits as f64)),
            mean(steps.iter().map(|s| s.storage_hits as f64)),
        );
    }
}

/// Per-family calls and milliseconds per token, averaged over every token.
pub fn print_families(label: &str, rows: &[Row]) {
    let mut totals: HashMap<&str, (u64, u64)> = HashMap::new();
    for entry in rows.iter().flat_map(|r| &r.entries) {
        let slot = totals.entry(entry.name.as_str()).or_default();
        slot.0 += entry.calls;
        slot.1 += entry.nanoseconds;
    }
    let tokens = rows.len().max(1) as f64;
    let mut sorted: Vec<_> = totals.into_iter().collect();
    sorted.sort_by_key(|(_, (_, ns))| std::cmp::Reverse(*ns));
    let all: f64 = sorted.iter().map(|(_, (_, ns))| *ns as f64).sum();
    println!("== {label}: per token (mean of {} tokens)", rows.len());
    println!(
        "{:<30} {:>8} {:>9} {:>6} {:>8}",
        "family", "calls", "ms", "share", "us/call"
    );
    for (name, (calls, ns)) in &sorted {
        println!(
            "{name:<30} {:>8.1} {:>9.1} {:>5.1}% {:>8.1}",
            *calls as f64 / tokens,
            *ns as f64 / 1e6 / tokens,
            100.0 * *ns as f64 / all.max(1.0),
            *ns as f64 / 1e3 / (*calls).max(1) as f64,
        );
    }
    println!(
        "sum of entries {:.0} ms/token; wall in this pass {:.0} ms/token",
        all / 1e6 / tokens,
        mean(rows.iter().map(|r| ms(r.wall)))
    );
}
