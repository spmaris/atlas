//! Published GGUF files against the safetensors checkpoint they were made of.
//! `ATLAS_QWEN4_GGUF_DIR` holds the Q4_K_M parts and the Q8_0 draft file,
//! `ATLAS_QWEN4_DIR` the safetensors checkpoint.

use std::path::PathBuf;

use atlas_checkpoint::{
    CheckpointIndex, CheckpointSource, GgmlType, Gguf, GgufLayout, GgufView, OwnedTensorPayload,
};
use atlas_core::StoredDType;
use atlas_testkit::{gguf_writer::quantize_q8_0, ok};

fn directory(variable: &str) -> PathBuf {
    match std::env::var_os(variable) {
        Some(value) => PathBuf::from(value),
        None => panic!("{variable} is not set"),
    }
}

fn whole(source: &str) -> GgufView {
    GgufView {
        name: source.to_owned(),
        source: source.to_owned(),
        layout: GgufLayout::Whole,
    }
}

fn read(index: &CheckpointIndex, name: &str) -> OwnedTensorPayload {
    let Some(tensor) = index.tensor_by_name(name) else {
        panic!("{name} is missing");
    };
    let elements = tensor.shape().iter().product::<u64>();
    let Some(bits) = tensor.dtype().storage_bits(elements) else {
        panic!("{name} has a partial block");
    };
    ok(index.read_tensor_payload_exact(name, bits / 8))
}

fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16))
        .collect()
}

/// ggml Q8_0 blocks of BF16 values, reordered into Atlas rows.
fn expected_rows(source: &[u8], columns: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for row in source.chunks_exact(columns * 2) {
        let blocks = quantize_q8_0(&bf16_values(row));
        out.extend(
            blocks
                .as_chunks::<34>()
                .0
                .iter()
                .flat_map(|block| &block[2..]),
        );
        out.extend(
            blocks
                .as_chunks::<34>()
                .0
                .iter()
                .flat_map(|block| &block[..2]),
        );
    }
    out
}

/// The tensors of a part must fill the file up to its end.
fn assert_directory_fills_files(gguf: &Gguf) {
    let mut total = 0;
    let mut size = 0;
    for (_, tensor) in gguf.tensors() {
        let range = tensor.absolute_range();
        total += (range.end - range.start).next_multiple_of(32);
    }
    for path in gguf.paths() {
        size += ok(std::fs::metadata(path)).len();
    }
    // What is not tensor data is headers, vocabulary included.
    assert!(total <= size, "{total} tensor bytes in {size}");
    assert!(size - total < 32 << 20, "{total} tensor bytes in {size}");
    let last = gguf
        .tensors()
        .map(|(_, tensor)| tensor.absolute_range().end);
    let largest = gguf
        .paths()
        .map(|path| ok(std::fs::metadata(path)).len())
        .max();
    assert_eq!(last.max().map(|end| end.next_multiple_of(32)), largest);
}

#[test]
#[ignore = "needs the Qwen4 GGUF and safetensors files"]
fn qwen4_gguf_files_match_their_safetensors_source() {
    let files = directory("ATLAS_QWEN4_GGUF_DIR");
    let root = directory("ATLAS_QWEN4_DIR");
    let source = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));

    let split = ok(Gguf::open(
        &files.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"),
    ));
    assert_eq!(split.paths().len(), 3);
    assert_eq!(split.tensors().len(), 882);
    assert_eq!(split.metadata().architecture(), Some("qwen4exp"));
    assert_directory_fills_files(&split);
    let language = "model.language_model";
    let mut pairs = Vec::new();
    for (name, tensor) in split.tensors() {
        let Some((layer, suffix)) = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split_once('.'))
        else {
            continue;
        };
        let original = match suffix {
            "hc_attn_up.weight" => "attn_hyper_connection.input_mix_weight_up.weight",
            "hc_ffn_up.weight" => "mlp_hyper_connection.input_mix_weight_up.weight",
            "ffn_gate_shexp.weight" => "mlp.shared_expert.gate_proj.weight",
            _ => continue,
        };
        pairs.push((
            name.to_owned(),
            format!("{language}.layers.{layer}.{original}"),
            tensor.ggml_type(),
        ));
    }
    compare(split, &source, &pairs);

    let draft = ok(Gguf::open(&files.join("mtp-Qwen4-35B-A3B-Q8_0.gguf")));
    assert_eq!(draft.tensors().len(), 32);
    assert_directory_fills_files(&draft);
    let pairs = [
        (
            "token_embd.weight".to_owned(),
            format!("{language}.embed_tokens.weight"),
            GgmlType::Q8_0,
        ),
        (
            "output.weight".to_owned(),
            "lm_head.weight".to_owned(),
            GgmlType::Q8_0,
        ),
    ];
    compare(draft, &source, &pairs);
}

fn compare(gguf: Gguf, source: &CheckpointIndex, pairs: &[(String, String, GgmlType)]) {
    let views: Vec<GgufView> = pairs.iter().map(|(name, ..)| whole(name)).collect();
    let index = ok(CheckpointIndex::from_gguf(gguf, &views));
    let mut plain = 0;
    let mut blocks = 0;
    for (name, original, _) in pairs {
        let ours = read(&index, name);
        let theirs = read(source, original);
        assert_eq!(ours.shape(), theirs.shape(), "{name}");
        assert_eq!(theirs.stored_dtype(), StoredDType::Bf16, "{original}");
        if ours.stored_dtype() == StoredDType::Bf16 {
            assert!(ours.bytes() == theirs.bytes(), "{name} differs");
            plain += 1;
        } else {
            assert_eq!(ours.stored_dtype(), StoredDType::Q8Block32, "{name}");
            let expected = expected_rows(theirs.bytes(), ours.shape()[1] as usize);
            assert!(ours.bytes() == expected, "{name} differs");
            blocks += 1;
        }
    }
    println!("{plain} BF16 tensors identical, {blocks} Q8_0 tensors equal ggml's quantisation");
    assert!(blocks > 0);
}
