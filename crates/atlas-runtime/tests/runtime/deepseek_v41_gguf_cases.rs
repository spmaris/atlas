//! The tiny DeepSeek-V4.1 model opened from GGUF files, on any backend.

use atlas_backend::ModelBackend;
use atlas_oracle::config::NumericsMode::{self, F32, UpstreamQat};
use atlas_runtime::Runtime;
use atlas_testkit::{
    deepseek_gguf_fixture::DenseStorage,
    deepseek_v41_engine_fixture::{EngineTiny, exact_config, with_engram},
    deepseek_v41_gguf_fixture::{GgufForm, TablePlace, TableStorage, V41Gguf},
};
use serde_json::Value;

use super::cases::{self, Device, Step};

/// Sizes whose sums are exact, with table rows as wide as a Q5_K block.
pub fn released_row_width() -> Value {
    let mut config = with_engram(exact_config());
    config["engram_head_dim"] = 256.into();
    config
}

pub fn open<B: ModelBackend>(file: &V41Gguf, mode: NumericsMode, device: &Device<B>) -> Runtime<B> {
    let (index, plan) = file.load(mode);
    cases::runtime_of(index, plan, file.token_classes(), (device.open)())
}

/// A short, a window-long and a longer prompt, each with 12 generated tokens.
fn runs<B: ModelBackend>(
    tiny: &EngineTiny,
    file: &V41Gguf,
    mode: NumericsMode,
    device: &Device<B>,
) -> Vec<Step> {
    let reference = tiny.oracle(mode);
    [1, 8, 30]
        .into_iter()
        .flat_map(|prompt| cases::generated(&mut open(file, mode, device), &reference, prompt, 12))
        .collect()
}

/// BF16 holds every published value, so the file gives the reference's bits
/// wherever its table lies.
pub fn lossless_files_equal_the_reference<B: ModelBackend>(device: &Device<B>) {
    let tiny = EngineTiny::new(with_engram(exact_config()));
    for place in [
        TablePlace::SameFile,
        TablePlace::LastPart,
        TablePlace::RenamedToLastPart,
        TablePlace::Apart,
    ] {
        let file = tiny.as_gguf(GgufForm {
            dense: DenseStorage::Bf16,
            table: TableStorage::Dense(DenseStorage::Bf16),
            place,
        });
        cases::assert_exact_steps(&runs(&tiny, &file, UpstreamQat, device));
        if place == TablePlace::SameFile {
            let steps = runs(&tiny, &file, F32, device);
            cases::assert_near_steps("lossless V4.1 GGUF", &steps, 1e-5);
        }
    }
}

/// Token, logit bits and digest of every step.
fn bits(steps: &[Step]) -> Vec<(u64, u32, Option<u64>)> {
    steps
        .iter()
        .map(|step| (step.token, step.logit.to_bits(), step.digest))
        .collect()
}

/// Quantised matrices and tables act exactly as the values they decode to,
/// which are not the published ones.
pub fn quantised_files_equal_their_decoded_values<B: ModelBackend>(device: &Device<B>) {
    let tiny = EngineTiny::new(released_row_width());
    let place = TablePlace::Apart;
    let q8 = TableStorage::Dense(DenseStorage::Q8_0);
    let q8_values = TableStorage::Dense(DenseStorage::F32OfQ8_0);
    for mode in [F32, UpstreamQat] {
        let mut seen = Vec::new();
        for (table, values) in [(q8, q8_values), (TableStorage::Q5K, TableStorage::F32OfQ5K)] {
            let run = |dense, table| {
                let file = tiny.as_gguf(GgufForm {
                    dense,
                    table,
                    place,
                });
                bits(&runs(&tiny, &file, mode, device))
            };
            let quantised = run(DenseStorage::Q8_0, table);
            assert_eq!(quantised, run(DenseStorage::F32OfQ8_0, values), "{mode:?}");
            seen.push(quantised);
            // Only the table differs from the published values.
            seen.push(run(DenseStorage::Bf16, table));
        }
        let published = run_published(&tiny, mode, device);
        seen.push(published);
        for (at, one) in seen.iter().enumerate() {
            assert!(
                !seen[..at].contains(one),
                "{mode:?}: form {at} changes nothing"
            );
        }
    }
}

fn run_published<B: ModelBackend>(
    tiny: &EngineTiny,
    mode: NumericsMode,
    device: &Device<B>,
) -> Vec<(u64, u32, Option<u64>)> {
    let file = tiny.as_gguf(GgufForm {
        dense: DenseStorage::Bf16,
        table: TableStorage::Dense(DenseStorage::Bf16),
        place: TablePlace::SameFile,
    });
    bits(&runs(tiny, &file, mode, device))
}

/// The form of the recommended download: a prompt read at once, token by token
/// and with reused caches.
pub fn quantised_prompts_and_reuse<B: ModelBackend>(device: &Device<B>) {
    let tiny = EngineTiny::new(released_row_width());
    let file = tiny.as_gguf(GgufForm {
        dense: DenseStorage::Q8_0,
        table: TableStorage::Q5K,
        place: TablePlace::Apart,
    });
    for mode in [F32, UpstreamQat] {
        cases::prompt_equals_single_tokens_in(|| open(&file, mode, device));
        cases::reuse_equals_fresh_runs_in(|| open(&file, mode, device));
    }
}
