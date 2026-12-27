use super::support::{report, run, step, turn};
use crate::{
    bench::report::{Report, Routing, Run},
    chat::{session::StepRecord, tests::support::ok},
};

#[test]
fn a_run_derives_its_timings_from_the_steps() {
    let steps = vec![
        step(10, 4_000_000, 2),
        step(11, 2_000_000, 4),
        step(12, 2_000_000, 0),
    ];
    let run = Run::from_turn(3, 1, "p", "t".to_owned(), &turn(steps, 1_000_000), 1);
    assert_eq!(
        (run.prompt_index, run.repeat, run.generated_tokens),
        (3, 1, 3)
    );
    assert_eq!(run.prefill_ms, 1.0);
    assert_eq!(run.time_to_first_token_ms, Some(5.0));
    assert_eq!(run.token_ids, [10, 11, 12]);
    assert_eq!(run.stop_reason, "TokenLimit");
    let all = ok(run.token_latency_ms.ok_or("none"));
    assert_eq!((all.mean, all.max), (8.0 / 3.0, 4.0));
    let warm = ok(run.warm_token_latency_ms.ok_or("none"));
    assert_eq!((warm.mean, warm.p50, warm.max), (2.0, 2.0, 2.0));
    assert_eq!(run.warm_tokens_per_second, Some(500.0));
    let routing = ok(run.routing_per_token.ok_or("none"));
    assert_eq!(routing.storage_hits, 2.0);
}

#[test]
fn warm_statistics_are_absent_when_the_run_is_shorter_than_the_warmup() {
    let run = Run::from_turn(
        0,
        0,
        "p",
        String::new(),
        &turn(vec![step(1, 1_000_000, 0)], 0),
        5,
    );
    assert!(run.warm_token_latency_ms.is_none() && run.warm_tokens_per_second.is_none());
    assert!(run.token_latency_ms.is_some());
}

#[test]
fn a_run_without_steps_has_no_timings() {
    let run = Run::from_turn(0, 0, "p", String::new(), &turn(Vec::new(), 0), 0);
    assert!(run.time_to_first_token_ms.is_none() && run.routing_per_token.is_none());
    assert!(Routing::mean(&[]).is_none());
}

#[test]
fn the_token_digest_is_fnv_over_the_ids_and_the_summary_chains_the_runs() {
    let first = run(0, &[1, 2, 3], 1);
    let second = run(1, &[1, 2, 3], 1);
    let third = run(2, &[1, 2, 4], 1);
    assert_eq!(first.token_digest, second.token_digest);
    assert_ne!(first.token_digest, third.token_digest);
    assert_eq!(first.token_digest.len(), 16);
    let a = report(vec![first.clone(), third.clone()]);
    let b = report(vec![third, first]);
    assert_ne!(a.summary.digest, b.summary.digest);
}

#[test]
fn equal_tokens_with_different_logits_differ_in_the_logits_digest_only() {
    let one = |digests: [Option<u64>; 2]| {
        let steps = digests
            .into_iter()
            .map(|logits_digest| StepRecord {
                logits_digest,
                ..step(7, 1_000_000, 0)
            })
            .collect();
        Run::from_turn(0, 0, "p", String::new(), &turn(steps, 0), 0)
    };
    let with = |digests| report(vec![one(digests)]);
    let base = with([Some(1), Some(2)]);
    let other = with([Some(1), Some(3)]);
    assert_eq!(base.summary.digest, other.summary.digest);
    assert_eq!(base.runs[0].token_digest, other.runs[0].token_digest);
    assert_ne!(base.runs[0].logits_digest, other.runs[0].logits_digest);
    assert_ne!(base.summary.logits_digest, other.summary.logits_digest);
    let digest = ok(base.summary.logits_digest.clone().ok_or("none"));
    let line = super::super::report::table(&base);
    assert!(
        line.ends_with(&format!(" logits_digest={digest}")),
        "{line}"
    );

    // One step without a digest: no value for the run, and none is printed.
    let partial = with([Some(1), None]);
    assert_eq!(partial.runs[0].logits_digest, None);
    assert_eq!(partial.summary.logits_digest, None);
    assert!(!super::super::report::table(&partial).contains("logits_digest="));
    let row = ok(super::super::report::table(&partial)
        .lines()
        .find(|line| line.starts_with("0 "))
        .map(str::to_owned)
        .ok_or("no row"));
    assert!(row.ends_with(" -"), "{row}");

    // The summary chains every run, and one run without a value leaves none.
    let first = one([Some(1), Some(2)]);
    let second = one([Some(3), Some(4)]);
    let third = one([Some(3), Some(5)]);
    let chained = report(vec![first.clone(), second.clone()]);
    assert_ne!(
        chained.summary.logits_digest,
        report(vec![first.clone(), third]).summary.logits_digest
    );
    assert_ne!(
        chained.summary.logits_digest,
        report(vec![second, first.clone()]).summary.logits_digest
    );
    let digest = ok(first.logits_digest.clone().ok_or("none"));
    let line = super::super::report::table(&chained);
    assert!(
        line.lines()
            .any(|row| row.starts_with("0 ") && row.ends_with(&digest)),
        "{line}"
    );
    let mixed = report(vec![first, one([Some(1), None])]);
    assert_eq!(mixed.summary.logits_digest, None);
}

#[test]
fn a_report_round_trips_through_json() {
    let original = report(vec![run(0, &[5, 6, 7], 2), run(1, &[8], 3)]);
    let text = ok(serde_json::to_string_pretty(&original));
    assert!(text.contains("\"schema\": 1"));
    let parsed: Report = ok(serde_json::from_str(&text));
    assert_eq!(parsed, original);
    assert_eq!(original.summary.runs, 2);
    assert_eq!(original.summary.total_generated_tokens, 4);
}

#[test]
fn the_required_weight_load_is_a_top_level_field() {
    let original = report(vec![run(0, &[5], 2)]);
    let value: serde_json::Value = ok(serde_json::to_value(&original));
    assert_eq!(value["required_weight_load_ms"], serde_json::json!(12.5));
}

#[test]
fn a_report_without_the_required_weight_load_still_parses() {
    let original = report(vec![run(0, &[5], 2)]);
    let mut value: serde_json::Value = ok(serde_json::to_value(&original));
    let removed = value
        .as_object_mut()
        .and_then(|object| object.remove("required_weight_load_ms"));
    assert!(removed.is_some());
    let parsed: Report = ok(serde_json::from_value(value));
    assert_eq!(parsed.required_weight_load_ms, 0.0);
    assert_eq!(parsed.runs, original.runs);
}

#[test]
fn the_routing_series_has_one_entry_per_step() {
    let mut first = step(10, 4_000_000, 2);
    first.summary.h2d_copy_nanoseconds = 1_000_000;
    first.summary.device_allocation_nanoseconds = 3_000_000;
    let mut second = step(11, 2_000_000, 4);
    second.summary.h2d_copy_nanoseconds = 500_000;
    second.summary.device_allocation_nanoseconds = 250_000;
    let source = turn(vec![first, second], 0);
    let run = Run::from_turn(0, 0, "p", String::new(), &source, 0);
    assert_eq!(run.routing_series.len(), source.steps.len());
    let expected = [(2.0, 1.0, 3.0), (4.0, 0.5, 0.25)];
    for (routing, (storage_hits, h2d_copy_ms, device_allocation_ms)) in
        run.routing_series.iter().zip(expected)
    {
        assert_eq!(routing.storage_hits, storage_hits);
        assert_eq!(routing.h2d_copy_ms, h2d_copy_ms);
        assert_eq!(routing.device_allocation_ms, device_allocation_ms);
    }
}

#[test]
fn a_report_without_the_routing_series_or_device_allocation_still_parses() {
    let original = report(vec![run(0, &[5, 6], 2)]);
    let mut value: serde_json::Value = ok(serde_json::to_value(&original));
    let run_value = &mut value["runs"][0];
    let removed = run_value
        .as_object_mut()
        .and_then(|object| object.remove("routing_series"));
    assert!(removed.is_some());
    let removed = run_value["routing_per_token"]
        .as_object_mut()
        .and_then(|object| object.remove("device_allocation_ms"));
    assert!(removed.is_some());
    let parsed: Report = ok(serde_json::from_value(value));
    assert!(parsed.runs[0].routing_series.is_empty());
    assert_eq!(
        parsed.runs[0]
            .routing_per_token
            .as_ref()
            .map(|routing| routing.device_allocation_ms),
        Some(0.0)
    );
}

#[test]
fn the_table_header_shows_the_summation_order() {
    let mut report = report(vec![run(0, &[1], 2)]);
    assert!(super::super::report::table(&report).starts_with("summation: sequential\n"));
    report.meta.summation = "parallel".to_owned();
    assert!(super::super::report::table(&report).starts_with("summation: parallel\n"));
    report.meta.arithmetic = "fast".to_owned();
    assert!(
        super::super::report::table(&report).starts_with("summation: parallel\narithmetic: fast\n")
    );
}

#[test]
fn a_report_written_before_the_arithmetic_field_reads_as_precise() {
    let mut value = ok(serde_json::to_value(report(vec![run(0, &[1], 2)])));
    value["meta"]
        .as_object_mut()
        .map(|meta| meta.remove("arithmetic"));
    let read: Report = ok(serde_json::from_value(value));
    assert_eq!(read.meta.arithmetic, "precise");
}

fn turn_over(ids: &[u64], window_ms: Option<u64>) -> crate::chat::session::TurnStats {
    let steps = ids.iter().map(|id| step(*id, 1_000_000, 0)).collect();
    let mut stats = turn(steps, 0);
    let start = std::time::Instant::now();
    stats.generated_window =
        window_ms.map(|ms| (start, start + std::time::Duration::from_millis(ms)));
    stats
}

#[test]
fn wall_tokens_per_second_counts_the_tokens_after_the_first_over_the_window() {
    let run = Run::from_turn(
        0,
        0,
        "p",
        String::new(),
        &turn_over(&[1, 2, 3, 4, 5], Some(200)),
        0,
    );
    assert_eq!(run.wall_decode_ms, Some(200.0));
    assert_eq!(run.wall_tok_s, Some(20.0));
    let single = Run::from_turn(0, 0, "p", String::new(), &turn_over(&[1], Some(0)), 0);
    assert!(single.wall_decode_ms.is_none() && single.wall_tok_s.is_none());
    let unstamped = Run::from_turn(0, 0, "p", String::new(), &turn_over(&[1, 2], None), 0);
    assert!(unstamped.wall_tok_s.is_none());
}

#[test]
fn the_summary_pools_wall_tokens_per_second_over_the_runs() {
    let fast = Run::from_turn(
        0,
        0,
        "p",
        String::new(),
        &turn_over(&[1, 2, 3], Some(100)),
        0,
    );
    let slow = Run::from_turn(
        1,
        0,
        "p",
        String::new(),
        &turn_over(&[1, 2, 3, 4, 5, 6], Some(400)),
        0,
    );
    let single = Run::from_turn(2, 0, "p", String::new(), &turn_over(&[1], None), 0);
    let report = report(vec![fast, slow, single]);
    // (2 + 5) tokens over 0.5 s.
    assert_eq!(report.summary.wall_tok_s, Some(14.0));
    let none = super::support::report(vec![run(0, &[1], 1)]);
    assert!(none.summary.wall_tok_s.is_none());
}

#[test]
fn the_summary_line_states_the_wall_rate_and_the_digest_setting() {
    let fast = Run::from_turn(
        0,
        0,
        "p",
        String::new(),
        &turn_over(&[1, 2, 3], Some(100)),
        0,
    );
    let mut report = report(vec![fast]);
    let line = super::super::report::table(&report);
    assert!(
        line.contains("tok/s=1000.00 wall_tok/s=20.00 warm_tok/s="),
        "{line}"
    );
    assert!(line.contains("logits_digests=on token_digest="), "{line}");
    assert!(
        line.contains("wall_tok/s  token_digest      logits_digest\n"),
        "{line}"
    );
    report.logits_digests = false;
    assert!(super::super::report::table(&report).contains("logits_digests=off token_digest="));
    let value: serde_json::Value = ok(serde_json::to_value(&report));
    assert_eq!(value["logits_digests"], serde_json::json!(false));
    assert_eq!(value["summary"]["wall_tok_s"], serde_json::json!(20.0));
    assert_eq!(value["runs"][0]["wall_tok_s"], serde_json::json!(20.0));
}

#[test]
fn a_report_without_the_wall_fields_or_digest_flag_still_parses() {
    let original = report(vec![run(0, &[5, 6], 2)]);
    let mut value: serde_json::Value = ok(serde_json::to_value(&original));
    if let Some(object) = value.as_object_mut() {
        object.remove("logits_digests");
    }
    if let Some(object) = value["summary"].as_object_mut() {
        object.remove("wall_tok_s");
    }
    if let Some(object) = value["runs"][0].as_object_mut() {
        object.remove("wall_tok_s");
        object.remove("wall_decode_ms");
    }
    let parsed: Report = ok(serde_json::from_value(value));
    assert!(parsed.logits_digests);
    assert!(parsed.summary.wall_tok_s.is_none() && parsed.runs[0].wall_tok_s.is_none());
}
