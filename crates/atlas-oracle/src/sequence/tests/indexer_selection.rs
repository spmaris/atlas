use super::reference::{IndexerReference, decode_rows, hadamard64, pool};
use super::{normed_inputs, rope_freqs, seq, setup, tokens};
use crate::config::NumericsMode;

/// Two f64 scores closer than `MARGIN * (1 + |score|)` are treated as tied:
/// the oracle's f32 scores (and its different row values, ~1e-6 off) may
/// legitimately order them either way, so those positions are skipped, counted.
const MARGIN: f64 = 1e-4;
/// The sweep below must really rank rows (visible rows > top-k, k-th and
/// (k+1)-th f64 scores separated by `MARGIN`) at least this often, or the
/// test fails instead of passing vacuously.
/// Measured: compared 342, skipped 73, trivial 185 (all-rows-visible) of 600.
const MIN_COMPARED: usize = 250;

fn token_stream(n: usize, multiplier: usize, offset: usize) -> Vec<u32> {
    (0..n)
        .map(|i| ((i * multiplier + offset) % 16) as u32)
        .collect()
}

/// The oracle's selection must be the top-k rows by an f64 recomputation of
/// `index_score = sum_h relu(q_h . row) * w_h` (model.py:417-427): `q` through
/// `wq_b`, RoPE, Hadamard (no FP4: F32 mode), `w` = `weights_proj(x)` scaled by
/// `head_dim^-0.5 * heads^-0.5`, visible rows only. Rows come from the
/// independent decode recurrence plus an explicit Hadamard, not from the
/// oracle's own rows. Shared with the code under test: the checkpoint readers
/// (`load_fp8`, `read_floats`), the E4M3 decoder, `ops::rope_inv_freqs`, and
/// the oracle's `attn_norm` stage as the input `x`.
#[test]
fn indexer_selection_is_the_top_k_of_an_independent_f64_score() {
    let streams = [(5, 3), (3, 1), (7, 11), (11, 2), (1, 5)];
    let (mut compared, mut skipped, mut trivial) = (0_usize, 0_usize, 0_usize);
    for index_topk in [1_usize, 2, 4] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (ck, args) = setup(dir.path(), &|c| c["index_topk"] = index_topk.into());
        let reference = IndexerReference::load(&ck, &args, 1);
        let inv_freqs = rope_freqs(&args);
        for (multiplier, offset) in streams {
            let all = token_stream(40, multiplier, offset);
            let out = seq(&ck, &args, &all, 2, NumericsMode::F32);
            let xs = normed_inputs(&out, 1);
            let index = pool(
                &ck,
                "layers.1.attn.indexer.compressor",
                4,
                args.index_head_dim,
                args.dim,
            );
            let rows: Vec<Vec<f64>> = decode_rows(
                &index,
                &xs,
                &inv_freqs,
                f64::from(args.norm_eps),
                args.rope_head_dim,
            )
            .iter()
            .map(|row| hadamard64(row))
            .collect();
            for (p, x) in xs.iter().enumerate() {
                let scores = reference.scores(x, p, &inv_freqs, &rows);
                let chosen = &out.selections[p][1].compressed;
                let k = index_topk.min(scores.len());
                assert_eq!(chosen.len(), k, "p {p}");
                let mut ranked: Vec<usize> = (0..scores.len()).collect();
                ranked.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
                if scores.len() <= k {
                    let mut all_rows = chosen.clone();
                    all_rows.sort_unstable();
                    assert_eq!(all_rows, ranked_sorted(&ranked), "p {p}");
                    trivial += 1;
                    continue;
                }
                let (kth, next) = (scores[ranked[k - 1]], scores[ranked[k]]);
                if kth - next < MARGIN * (1.0 + kth.abs()) {
                    skipped += 1;
                    continue;
                }
                let mut want = ranked[..k].to_vec();
                want.sort_unstable();
                let mut got = chosen.clone();
                got.sort_unstable();
                assert_eq!(got, want, "topk {index_topk} stream {multiplier} p {p}");
                compared += 1;
            }
        }
    }
    assert!(
        compared >= MIN_COMPARED,
        "only {compared} positions truly ranked (skipped {skipped}, trivial {trivial})"
    );
}

fn ranked_sorted(ranked: &[usize]) -> Vec<usize> {
    let mut sorted = ranked.to_vec();
    sorted.sort_unstable();
    sorted
}

#[test]
fn indexer_selection_is_visible_bounded_and_nested() {
    let all = tokens(20);
    let mut picks = Vec::new();
    for index_topk in [1_usize, 4] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (ck, args) = setup(dir.path(), &|c| c["index_topk"] = index_topk.into());
        let out = seq(&ck, &args, &all, 2, NumericsMode::F32);
        let mut per_position = Vec::new();
        assert_eq!(out.selections.len(), all.len());
        for (p, row) in out.selections.iter().enumerate().take(all.len()) {
            let sel = &row[1];
            let visible = (p + 1) / 4;
            assert_eq!(sel.compressed.len(), index_topk.min(visible), "p {p}");
            assert!(sel.compressed.iter().all(|j| *j < visible), "p {p}");
            let mut unique = sel.compressed.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), sel.compressed.len(), "p {p}");
            per_position.push(sel.compressed.clone());
        }
        picks.push(per_position);
    }
    for (p, (one, four)) in picks[0].iter().zip(&picks[1]).enumerate() {
        if let Some(first) = one.first() {
            assert_eq!(four.first(), Some(first), "p {p}");
        }
    }
}
