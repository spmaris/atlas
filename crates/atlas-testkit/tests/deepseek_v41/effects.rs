//! Every size limit of the tiny model must take effect within its token run;
//! otherwise agreement with the reference would say nothing about it.
use atlas_oracle::deepseek_v41::PositionTrace;
use atlas_oracle::deepseek_v41::indexer::select_rows;
use atlas_testkit::deepseek_v41_tiny_fixture::{
    TINY_TOKENS, tiny_config_json, write_tiny_checkpoint,
};
use atlas_testkit::ok;

use super::support::{MODES, load, run, tiny_model};

/// First position whose logits differ when one config field is changed.
fn first_change(field: &str, value: serde_json::Value) -> Option<usize> {
    let directory = ok(tempfile::tempdir());
    ok(write_tiny_checkpoint(directory.path()));
    let mut json = tiny_config_json();
    let (base, _) = run(&load(directory.path(), &json, MODES[0]), TINY_TOKENS.len());
    json[field] = value;
    let (other, _) = run(&load(directory.path(), &json, MODES[0]), TINY_TOKENS.len());
    base.iter()
        .zip(&other)
        .position(|(a, b)| a.logits != b.logits)
}

fn rows(position: &PositionTrace, layer: usize) -> &[usize] {
    match &position.layers[layer].attention.compressed_rows {
        Some(rows) => rows,
        None => panic!("layer {layer} attends to no compressed rows"),
    }
}

#[test]
fn window_drops_old_positions() {
    let (_directory, model) = tiny_model(MODES[0]);
    let (positions, _) = run(&model, TINY_TOKENS.len());
    for (position, trace) in positions.iter().enumerate() {
        for layer in &trace.layers {
            assert_eq!(layer.attention.window_len, (position + 1).min(8));
        }
    }
    // Position 8 is the first with a row outside a window of 8.
    assert_eq!(first_change("window_size", serde_json::json!(9)), Some(8));
}

#[test]
fn top_k_cuts_rows_in_every_selecting_layer() {
    let (_directory, model) = tiny_model(MODES[0]);
    let (positions, _) = run(&model, TINY_TOKENS.len());
    for (layer, ratio) in [(2, 2), (4, 2), (6, 1), (8, 1)] {
        let last_rows = |position: usize| {
            let visible = (position + 1) / ratio;
            (visible.saturating_sub(4)..visible).collect::<Vec<_>>()
        };
        let mut chosen_by_score = 0;
        for (position, trace) in positions.iter().enumerate() {
            let visible = (position + 1) / ratio;
            assert_eq!(rows(trace, layer).len(), visible.min(4));
            chosen_by_score += usize::from(rows(trace, layer) != last_rows(position));
        }
        assert!(chosen_by_score > 10, "layer {layer}: {chosen_by_score}");
    }
    // Four rows of ratio 1 are full at position 3, the fifth is cut at 4.
    assert_eq!(first_change("index_topk", serde_json::json!(5)), Some(4));
}

#[test]
fn layers_without_an_indexer_reuse_the_selection() {
    let (_directory, model) = tiny_model(MODES[0]);
    let (positions, _) = run(&model, TINY_TOKENS.len());
    let mut own_differs = 0;
    for trace in &positions {
        for (reader, source) in [(3, 2), (5, 4), (7, 6), (9, 8)] {
            assert_eq!(rows(trace, reader), rows(trace, source));
            assert!(trace.layers[reader].attention.selection.is_none());
        }
        own_differs += usize::from(rows(trace, 8) != rows(trace, 6));
    }
    assert!(own_differs > 10, "{own_differs}");
}

#[test]
fn candidate_mask_changes_the_restricted_selection() {
    let (_directory, model) = tiny_model(MODES[0]);
    let (positions, _) = run(&model, TINY_TOKENS.len());
    let (mut cut, mut changed) = (0, 0);
    for (position, trace) in positions.iter().enumerate() {
        let source = match &trace.layers[6].attention.selection {
            Some(selection) => selection,
            None => panic!("layer 6 selects"),
        };
        let reader = match &trace.layers[8].attention.selection {
            Some(selection) => selection,
            None => panic!("layer 8 selects"),
        };
        let mask = match &source.candidates {
            Some(mask) => mask,
            None => panic!("layer 6 publishes candidates"),
        };
        assert_eq!(mask.len(), position + 1);
        assert!(mask[position], "the newest row stays a candidate");
        assert!(reader.rows.iter().all(|row| mask[*row]));
        cut += usize::from(mask.contains(&false));
        let free = select_rows(&reader.scores, position + 1, 4);
        changed += usize::from(free != reader.rows);
    }
    // Three blocks of two rows are full at position 5.
    assert_eq!(cut, TINY_TOKENS.len() - 6);
    assert!(changed > 10, "{changed}");
}

#[test]
fn incomplete_group_waits_outside_the_rows() {
    let (_directory, model) = tiny_model(MODES[0]);
    for prompt in [8, 9] {
        let mut state = model.new_state();
        let positions = ok(model.forward(&mut state, &TINY_TOKENS[..prompt]));
        for source in [2, 4] {
            assert_eq!(state.memory(source).compressed_len(), 4);
            assert_eq!(state.memory(source).waiting(), prompt - 8);
            let completes = positions[prompt - 1].layers[source]
                .attention
                .compressed
                .is_some();
            assert_eq!(completes, prompt == 8);
        }
        assert_eq!(state.memory(6).compressed_len(), prompt);
        // The waiting token must reach the row it completes later.
        if prompt == 9 {
            let next = ok(model.forward(&mut state, &TINY_TOKENS[9..10]));
            let (whole, _) = run(&model, 10);
            assert_eq!(next[0], whole[9]);
            assert_eq!(state.memory(2).waiting(), 0);
        }
    }
}

#[test]
fn engram_gates_and_swiglu_limits_are_active() {
    let (_directory, model) = tiny_model(MODES[0]);
    let (positions, _) = run(&model, TINY_TOKENS.len());
    let mut clamped = 0;
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for trace in &positions {
        for (index, layer) in trace.layers.iter().enumerate() {
            clamped += layer.moe.clamped_values;
            assert_eq!(layer.engram.is_some(), index == 1 || index == 4);
            for gate in layer.engram.iter().flat_map(|engram| &engram.gates) {
                low = low.min(*gate);
                high = high.max(*gate);
            }
        }
    }
    assert!(clamped > 100, "{clamped}");
    assert!(low < 0.4 && high > 0.6, "gates {low}..{high}");
}
