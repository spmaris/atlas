use crate::bench::{
    pair::{self, PairReport, PairTotals},
    streams_run::{self, StreamRun, StreamsReport},
};

// Both tables print a digest over token ids, and say so in its name.

#[test]
fn the_pair_rows_line_names_its_digest_as_a_token_digest() {
    let line = pair::table(&PairReport {
        prompts: Vec::new(),
        totals: PairTotals {
            plain_step_ms: None,
            pair_step_ms: None,
            pair_extra_ms: None,
            plain_tokens_per_second: None,
            paired_tokens_per_second: None,
            pair_steps: 0,
            plain_steps: 0,
            all_equal: true,
            digest: "00".to_owned(),
        },
    });
    assert!(line.ends_with(" all_equal=true token_digest=00"), "{line}");
}

#[test]
fn the_streams_table_names_its_digests_as_token_digests() {
    let text = streams_run::table(&StreamsReport {
        streams: 1,
        summation: "sequential",
        arithmetic: "precise",
        kv_cache_bytes: 0,
        prefill_ms: 0.0,
        decode_ms: 0.0,
        generated_tokens: 0,
        tokens_per_second: 0.0,
        full_steps: 0,
        full_step_ms: None,
        per_stream_tokens_per_second: None,
        alone_step_ms: None,
        marginal_ms_per_extra_stream: None,
        alone_equal: None,
        peak_device_used_bytes: None,
        digest: "00".to_owned(),
        runs: vec![StreamRun {
            prompt_tokens: 1,
            token_ids: Vec::new(),
            token_digest: "01".to_owned(),
            alone_equal: None,
            first_divergence: None,
        }],
    });
    assert!(
        text.starts_with("stream  prompt_tok  gen_tok  token_digest\n"),
        "{text}"
    );
    assert!(text.ends_with(" token_digest=00"), "{text}");
}
