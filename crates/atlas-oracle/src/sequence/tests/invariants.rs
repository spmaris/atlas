use std::collections::BTreeMap;

use super::{MODES, assert_outputs_identical, bits, seq, setup, tensor, tokens};
use crate::config::NumericsMode;
use crate::error::OracleError;
use crate::model::{ForwardOptions, forward};
use crate::sequence::{ForwardSequenceOptions, SequenceOutput, forward_sequence};

#[test]
fn one_token_sequence_equals_forward_at_position_zero() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    for mode in MODES {
        let output = seq(&ck, &args, &[3], 3, mode);
        let single = forward(
            &ck,
            &args,
            &ForwardOptions {
                token: 3,
                position: 0,
                layers: 3,
                numerics: mode,
                pin_routing: BTreeMap::new(),
            },
        )
        .expect("forward");
        assert_eq!(output.positions.len(), 1);
        assert_outputs_identical(&output.positions[0], &single, &format!("{mode:?}"));
    }
}

#[test]
fn position_p_does_not_depend_on_later_tokens() {
    for index_topk in [4, 1] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (ck, args) = setup(dir.path(), &|c| c["index_topk"] = index_topk.into());
        let all = tokens(11);
        for mode in MODES {
            let full = seq(&ck, &args, &all, 3, mode);
            for p in 0..all.len() {
                let prefix = seq(&ck, &args, &all[..=p], 3, mode);
                let context = format!("{mode:?} topk {index_topk} p {p}");
                assert_outputs_identical(&full.positions[p], &prefix.positions[p], &context);
                assert_eq!(full.selections[p], prefix.selections[p], "{context}");
            }
        }
    }
}

// (c) The past matters. Same token at the same position, different prefix:
// rotary position and the token itself are held fixed, so only attention over
// history (and the compressor rows) can make the logits differ.
#[test]
fn history_changes_the_logits() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    let last_logits = |all: &[u32], mode| {
        let out = seq(&ck, &args, all, 3, mode);
        bits(&out.positions[all.len() - 1].logits)
    };
    for mode in MODES {
        let (t, x, y) = (7, 2, 9);
        assert_ne!(
            last_logits(&[x, t], mode),
            last_logits(&[y, t], mode),
            "{mode:?}: position 1 ignored token 0"
        );
        // Longer run where only token 0 differs; position 5 is inside the
        // window of 8, so token 0 is attended directly.
        let a = tokens(6);
        let mut b = a.clone();
        b[0] = (b[0] + 1) % 16;
        assert_ne!(
            last_logits(&a, mode),
            last_logits(&b, mode),
            "{mode:?}: position 5 ignored token 0 inside its window"
        );
    }
}

#[test]
fn out_of_window_tokens_do_not_change_attention() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    assert_eq!(args.window_size, 8);
    let base = tokens(10);
    for mode in MODES {
        let reference = seq(&ck, &args, &base, 1, mode);
        assert_eq!(
            reference.selections[9][0].window,
            (2..=9).collect::<Vec<_>>()
        );
        assert!(reference.selections[9][0].compressed.is_empty());
        let attn = |out: &SequenceOutput, p: usize| {
            bits(tensor(&out.positions[p].stages, "layer_0_attn_out"))
        };
        // Token 0 is outside position 9's window (keys 2..=9).
        let mut outside = base.clone();
        outside[0] = (outside[0] + 1) % 16;
        let changed = seq(&ck, &args, &outside, 1, mode);
        assert_eq!(attn(&reference, 9), attn(&changed, 9), "{mode:?}");
        let mut inside = base.clone();
        inside[2] = (inside[2] + 1) % 16;
        let changed = seq(&ck, &args, &inside, 1, mode);
        assert_ne!(attn(&reference, 9), attn(&changed, 9), "{mode:?}");
        assert_eq!(reference.selections.len(), base.len());
        for (p, row) in reference.selections.iter().enumerate().take(base.len()) {
            let lo = p.saturating_sub(7);
            assert_eq!(row[0].window, (lo..=p).collect::<Vec<_>>());
        }
    }
}

#[test]
fn empty_and_invalid_inputs_are_typed_errors() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (ck, args) = setup(dir.path(), &|_| {});
    let base = ForwardSequenceOptions {
        tokens: vec![],
        layers: 1,
        numerics: NumericsMode::F32,
        pin_routing: BTreeMap::new(),
    };
    assert!(matches!(
        forward_sequence(&ck, &args, &base),
        Err(OracleError::EmptySequence)
    ));
    let bad_token = ForwardSequenceOptions {
        tokens: vec![16],
        ..base.clone()
    };
    assert!(matches!(
        forward_sequence(&ck, &args, &bad_token),
        Err(OracleError::InvalidToken { .. })
    ));
    let zero_layers = ForwardSequenceOptions {
        tokens: vec![1],
        layers: 0,
        ..base
    };
    assert!(forward_sequence(&ck, &args, &zero_layers).is_err());
}
