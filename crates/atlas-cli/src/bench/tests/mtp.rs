use crate::bench::mtp::{DraftReport, DraftTotals, table};

fn totals(logits_digests: bool) -> DraftTotals {
    DraftTotals {
        policy: "adaptive",
        tau: 0.0,
        depth: 1,
        p_min: 0.0,
        plain_step_ms: None,
        draft_step_ms: None,
        plain_tokens_per_second: None,
        draft_tokens_per_second: None,
        draft_rate: None,
        acceptance: None,
        tokens_per_walk: None,
        head_ms: None,
        walk_mean_ms: None,
        walk_p50_ms: None,
        drafted: 0,
        accepted: 0,
        rollbacks: 0,
        trunk_walks: 0,
        walks_by_drafts: [0; 4],
        drafted_by_depth: [0; 3],
        accepted_by_depth: [0; 3],
        walks_by_emitted: [0; 5],
        all_equal: true,
        logits_digests,
        digest: "00".to_owned(),
    }
}

#[test]
fn the_draft_line_and_json_state_the_digest_setting() {
    for (on, word) in [(true, "on"), (false, "off")] {
        let report = DraftReport {
            prompts: Vec::new(),
            totals: totals(on),
        };
        let line = table(&report);
        assert!(line.contains("mtp_draft policy=adaptive "), "{line}");
        assert!(line.contains("gen_tok  token_digest      equal"), "{line}");
        assert!(
            line.contains(&format!(
                "all_equal=true logits_digests={word} token_digest=00"
            )),
            "{line}"
        );
        let value = match serde_json::to_value(&report) {
            Ok(value) => value,
            Err(error) => panic!("{error}"),
        };
        assert_eq!(value["totals"]["logits_digests"], serde_json::json!(on));
        assert_eq!(value["totals"]["policy"], serde_json::json!("adaptive"));
    }
}
