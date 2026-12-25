use atlas_models::ModelError;
use atlas_testkit::{
    deepseek_gguf_fixture::DenseStorage,
    deepseek_v41_engine_fixture::EngineTiny,
    deepseek_v41_gguf_fixture::{GgufForm, Metadata, TablePlace, TableStorage},
    gguf_writer::MetaValue,
};

use super::{
    deepseek_v41::CPU,
    deepseek_v41_gguf_cases::{self as cases, released_row_width},
};

#[test]
fn lossless_files_equal_the_reference() {
    cases::lossless_files_equal_the_reference(&CPU);
}

#[test]
fn quantised_files_equal_their_decoded_values() {
    cases::quantised_files_equal_their_decoded_values(&CPU);
}

#[test]
fn a_quantised_prompt_equals_single_tokens_and_reused_caches() {
    cases::quantised_prompts_and_reuse(&CPU);
}

fn error_of(edit: impl FnOnce(&mut Metadata)) -> ModelError {
    let form = GgufForm {
        dense: DenseStorage::Q8_0,
        table: TableStorage::Q5K,
        place: TablePlace::SameFile,
    };
    match EngineTiny::new(released_row_width())
        .as_gguf_with(form, edit)
        .try_load()
    {
        Ok(_) => panic!("the edited file was accepted"),
        Err(error) => error,
    }
}

#[test]
fn missing_settings_are_all_named() {
    let missing = [
        "deepseek41.ple.layers",
        "deepseek41.engram.pad_token_id",
        "deepseek41.attention.indexer.candidate_block_size",
        "tokenizer.ggml.tokens",
    ];
    let error = error_of(|keys| {
        for key in missing {
            assert!(keys.remove(key).is_some(), "{key}");
        }
    });
    let text = error.to_string();
    for key in missing {
        assert!(text.contains(key), "{key}: {text}");
    }
}

#[test]
fn settings_that_contradict_the_file_are_refused() {
    let one_more = |list: &mut MetaValue| match list {
        MetaValue::Array(_, values) => match values.first_mut() {
            Some(MetaValue::U64(value)) => *value += 2,
            other => panic!("{other:?}"),
        },
        other => panic!("{other:?}"),
    };
    // Another hash would read other rows without any other sign.
    for key in [
        "deepseek41.ple.layer_multipliers",
        "deepseek41.ple.head_offsets",
    ] {
        let error = error_of(|keys| match keys.get_mut(key) {
            Some(list) => one_more(list),
            None => panic!("no {key}"),
        });
        assert!(
            matches!(error, ModelError::GgufSettings(_)),
            "{key}: {error:?}"
        );
    }
    // A size that changes the row count fails the plan's own check first; two
    // swapped sizes keep the count, and only the hash constants tell.
    let sizes = "deepseek41.ple.head_vocab_sizes";
    let error = error_of(|keys| match keys.get_mut(sizes) {
        Some(list) => one_more(list),
        None => panic!("no {sizes}"),
    });
    assert!(
        matches!(error, ModelError::EngramTableRows { layer: 1, .. }),
        "{error:?}"
    );
    let error = error_of(|keys| match keys.get_mut(sizes) {
        Some(MetaValue::Array(_, values)) => values.swap(0, 1),
        other => panic!("{other:?}"),
    });
    assert!(matches!(error, ModelError::GgufSettings(_)), "{error:?}");
    assert!(error.to_string().contains(sizes), "{error}");
    let error = error_of(|keys| {
        keys.insert(
            "deepseek41.expert_gating_func".to_owned(),
            MetaValue::U32(2),
        );
    });
    assert!(error.to_string().contains("expert_gating_func"), "{error}");
}
