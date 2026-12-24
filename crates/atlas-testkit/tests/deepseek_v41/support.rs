use std::path::Path;

use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::{
    DeepSeekV41Config, DeepSeekV41Model, DeepSeekV41State, PositionTrace,
};
use atlas_testkit::deepseek_v41_tiny_fixture::{
    TINY_TOKENS, tiny_config_json, tiny_token_classes, write_tiny_checkpoint,
};
use atlas_testkit::ok;

pub const MODES: [NumericsMode; 2] = [NumericsMode::UpstreamQat, NumericsMode::F32];

pub fn load(directory: &Path, json: &serde_json::Value, mode: NumericsMode) -> DeepSeekV41Model {
    let config = ok(DeepSeekV41Config::from_json(json));
    let classes = tiny_token_classes(config.vocab_size);
    ok(DeepSeekV41Model::load(directory, config, &classes, mode))
}

/// The tiny model from a checkpoint written for this call. Routed experts and
/// table rows are read on use, so the directory comes along.
pub fn tiny_model(mode: NumericsMode) -> (tempfile::TempDir, DeepSeekV41Model) {
    let directory = ok(tempfile::tempdir());
    ok(write_tiny_checkpoint(directory.path()));
    let model = load(directory.path(), &tiny_config_json(), mode);
    (directory, model)
}

/// Runs `TINY_TOKENS`: the first `prompt` tokens in one chunk, the rest one by
/// one.
pub fn run(model: &DeepSeekV41Model, prompt: usize) -> (Vec<PositionTrace>, DeepSeekV41State) {
    let mut state = model.new_state();
    let mut positions = ok(model.forward(&mut state, &TINY_TOKENS[..prompt]));
    for token in &TINY_TOKENS[prompt..] {
        positions.extend(ok(model.forward(&mut state, &[*token])));
    }
    (positions, state)
}
