use super::reference::{decode_rows, hadamard64, pool};
use super::{normed_inputs, rope_freqs, seq, setup, tensor, tokens};
use crate::config::{ModelArgs, NumericsMode};

/// Relative-plus-absolute tolerance for f32 oracle rows against the f64
/// reference. Basis: the oracle accumulates in f32 (blocked dots over
/// `dim` = 128 terms, a softmax pool over 2 * ratio <= 128 terms, an RMS norm
/// over `head_dim` = 128 terms, and for indexer rows a 128-term Hadamard);
/// each stage contributes a few ulp (2^-24 ~ 6e-8). Measured worst scaled
/// error: 7.3e-7 (main rows), 4.8e-7 (indexer rows), 2.9e-7 (ratio 128); the
/// bound is ~7x the worst of them (it was a loose `1e-4` before).
const ROW_TOLERANCE: f64 = 5e-6;

fn assert_rows_close(actual: &[f32], expected: &[Vec<f64>], d: usize, context: &str) {
    assert_eq!(actual.len(), expected.len() * d, "{context}: row count");
    for (i, got) in actual.iter().enumerate() {
        let want = expected[i / d][i % d];
        let error = (f64::from(*got) - want).abs() / (1.0 + want.abs());
        assert!(
            error <= ROW_TOLERANCE,
            "{context}: element {i}: {got} vs {want} (error {error})"
        );
    }
}

fn index_rows(
    ck: &crate::safetensors::Checkpoint,
    args: &ModelArgs,
    xs: &[&[f32]],
) -> Vec<Vec<f64>> {
    let index = pool(
        ck,
        "layers.1.attn.indexer.compressor",
        4,
        args.index_head_dim,
        args.dim,
    );
    decode_rows(
        &index,
        xs,
        &rope_freqs(args),
        f64::from(args.norm_eps),
        args.rope_head_dim,
    )
}

/// Ratio 4: the prefill rows must equal an independent run of upstream's
/// token-by-token decode branch, over 11 tokens: windows 0 and 1 complete, the
/// third window partial. The indexer rows are compared element-wise after an
/// explicit f64 Sylvester Hadamard (n^-0.5 scale) of the decode rows, which
/// are pre-rotation with RoPE already applied (model.py:363-372 then
/// `rotate_activation`). F32 mode, where no FP4 step sits between rotation and
/// the observable `layer_1_attn_indexer_kv` stage.
#[test]
fn ratio_4_rows_match_the_incremental_decode_recurrence() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    let out = seq(&ck, &args, &tokens(11), 2, NumericsMode::F32);
    let xs = normed_inputs(&out, 1);
    let rows = |name: &str| -> &[f32] { tensor(&out.sequence_stages, name) };
    let main = pool(&ck, "layers.1.attn.compressor", 4, args.head_dim, args.dim);
    let expected = decode_rows(
        &main,
        &xs,
        &rope_freqs(&args),
        f64::from(args.norm_eps),
        args.rope_head_dim,
    );
    assert_eq!(expected.len(), 2);
    assert_rows_close(
        rows("layer_1_attn_compressed_kv"),
        &expected,
        args.head_dim,
        "main",
    );
    let rotated: Vec<Vec<f64>> = index_rows(&ck, &args, &xs)
        .iter()
        .map(|row| hadamard64(row))
        .collect();
    assert_eq!(rotated.len(), 2);
    assert_rows_close(
        rows("layer_1_attn_indexer_kv"),
        &rotated,
        args.index_head_dim,
        "indexer",
    );
}

/// Ratio 128 over 130 tokens: the first row appears at token 127 (position
/// 127 sees one row, 128 and 129 still one) and equals the decode recurrence.
#[test]
fn ratio_128_row_crosses_the_boundary() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    let out = seq(&ck, &args, &tokens(130), 3, NumericsMode::F32);
    let xs = normed_inputs(&out, 2);
    let main = pool(
        &ck,
        "layers.2.attn.compressor",
        128,
        args.head_dim,
        args.dim,
    );
    let expected = decode_rows(
        &main,
        &xs,
        &rope_freqs(&args),
        f64::from(args.norm_eps),
        args.rope_head_dim,
    );
    assert_eq!(expected.len(), 1);
    assert_rows_close(
        tensor(&out.sequence_stages, "layer_2_attn_compressed_kv"),
        &expected,
        args.head_dim,
        "ratio 128",
    );
    for p in [0, 126, 127, 128, 129] {
        let sel = &out.selections[p][2];
        let rows: Vec<usize> = if p >= 127 { vec![0] } else { vec![] };
        assert_eq!(sel.compressed, rows, "position {p}");
        assert_eq!(sel.window.len(), (p + 1).min(8));
    }
}
