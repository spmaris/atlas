//! A prompt in one chunk and the same tokens one by one take different code
//! paths and must agree in every traced value.
use atlas_oracle::error::OracleError;
use atlas_testkit::deepseek_v41_tiny_fixture::TINY_TOKENS;
use atlas_testkit::ok;

use super::support::{MODES, run, tiny_model};

#[test]
fn whole_prompt_equals_token_by_token() {
    for mode in MODES {
        let (_directory, model) = tiny_model(mode);
        let (whole, _) = run(&model, TINY_TOKENS.len());
        // 9 leaves half a group waiting in the ratio-2 layers and is one more
        // than the window holds; 20 does neither.
        for prompt in [1, 9, 20] {
            let (mixed, _) = run(&model, prompt);
            assert_eq!(whole.len(), mixed.len());
            for (position, (a, b)) in whole.iter().zip(&mixed).enumerate() {
                for (layer, (a, b)) in a.layers.iter().zip(&b.layers).enumerate() {
                    assert_eq!(
                        a, b,
                        "{mode:?} prompt {prompt} position {position} layer {layer}"
                    );
                }
                assert_eq!(
                    a.logits, b.logits,
                    "{mode:?} prompt {prompt} position {position}"
                );
            }
        }
    }
}

#[test]
fn several_tokens_after_the_start_are_refused() {
    let (_directory, model) = tiny_model(MODES[0]);
    let mut state = model.new_state();
    ok(model.forward(&mut state, &[1, 2]));
    let refused = OracleError::ChunkAfterStart {
        position: 2,
        tokens: 2,
    };
    assert_eq!(model.forward(&mut state, &[3, 4]), Err(refused));
}
