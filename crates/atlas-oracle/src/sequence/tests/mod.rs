use std::collections::BTreeMap;
use std::path::Path;

use super::{ForwardSequenceOptions, SequenceOutput, forward_sequence};
use crate::config::{ModelArgs, NumericsMode};
use crate::model::ForwardOutput;
use crate::ops;
use crate::safetensors::Checkpoint;
use crate::summary::{Stage, StageValue};
use crate::synthetic;

mod compressed_rows;
mod indexer_selection;
mod invariants;
mod reference;

const MODES: [NumericsMode; 2] = [NumericsMode::F32, NumericsMode::UpstreamQat];

fn setup(dir: &Path, mutate: &dyn Fn(&mut serde_json::Value)) -> (Checkpoint, ModelArgs) {
    let mut config = synthetic::tiny_config_json();
    mutate(&mut config);
    let args = ModelArgs::from_json_str(&config.to_string()).expect("tiny args");
    let tensors = synthetic::tiny_tensors(&args, 0x5EED);
    synthetic::write_checkpoint(dir, &config, &tensors, 2).expect("write checkpoint");
    (Checkpoint::open(dir).expect("open"), args)
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| ((i * 5 + 3) % 16) as u32).collect()
}

fn seq(
    ck: &Checkpoint,
    args: &ModelArgs,
    tokens: &[u32],
    layers: usize,
    numerics: NumericsMode,
) -> SequenceOutput {
    let options = ForwardSequenceOptions {
        tokens: tokens.to_vec(),
        layers,
        numerics,
        pin_routing: BTreeMap::new(),
    };
    forward_sequence(ck, args, &options).expect("sequence forward")
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn assert_stages_identical(actual: &[Stage], expected: &[Stage], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: stage count");
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.name, e.name, "{context}: stage order");
        match (&a.value, &e.value) {
            (
                StageValue::Tensor {
                    shape: sa,
                    values: va,
                },
                StageValue::Tensor {
                    shape: se,
                    values: ve,
                },
            ) => {
                assert_eq!(sa, se, "{context}: {} shape", a.name);
                assert_eq!(bits(va), bits(ve), "{context}: {} values", a.name);
            }
            (
                StageValue::Routing {
                    ids: ia,
                    scores: sa,
                    weights: wa,
                },
                StageValue::Routing {
                    ids: ie,
                    scores: se,
                    weights: we,
                },
            ) => {
                assert_eq!(ia, ie, "{context}: {} ids", a.name);
                assert_eq!(bits(sa), bits(se), "{context}: {} scores", a.name);
                assert_eq!(bits(wa), bits(we), "{context}: {} weights", a.name);
            }
            (StageValue::Token(ta), StageValue::Token(te)) => {
                assert_eq!(ta, te, "{context}: {}", a.name);
            }
            _ => panic!("{context}: {} changed kind", a.name),
        }
    }
}

fn assert_outputs_identical(actual: &ForwardOutput, expected: &ForwardOutput, context: &str) {
    assert_stages_identical(&actual.stages, &expected.stages, context);
    assert_eq!(bits(&actual.logits), bits(&expected.logits), "{context}");
    assert_eq!(actual.selected_token, expected.selected_token, "{context}");
}

fn tensor<'a>(stages: &'a [Stage], name: &str) -> &'a [f32] {
    for stage in stages {
        if stage.name == name {
            if let StageValue::Tensor { values, .. } = &stage.value {
                return values;
            }
        }
    }
    panic!("no tensor stage {name}");
}

fn rope_freqs(args: &ModelArgs) -> Vec<f32> {
    ops::rope_inv_freqs(
        args.rope_head_dim,
        args.original_seq_len,
        args.compress_rope_theta,
        args.rope_factor,
        args.beta_fast,
        args.beta_slow,
    )
}

fn normed_inputs(out: &SequenceOutput, layer: usize) -> Vec<&[f32]> {
    out.positions
        .iter()
        .map(|p| tensor(&p.stages, &format!("layer_{layer}_attn_norm")))
        .collect()
}
