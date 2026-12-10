use serde_json::{Value, json};

use super::super::math::Precision;
use super::super::moe::ExpertMat;
use super::super::packed::{PackedMat, detect_pack, e2m1, e4m3, load_packed_expert};
use super::tiny_config;
use crate::error::OracleError;
use crate::safetensors::{Checkpoint, TensorSpec, write_safetensors};

fn manifest(mutate: &dyn Fn(&mut Value)) -> Value {
    let mut m = json!({"quantization": {
        "value_format": "e2m1", "block_size": 16, "scale_dtype": "F8_E4M3", "tensor_scale": true
    }});
    mutate(&mut m["quantization"]);
    m
}

fn detect(m: &Value) -> Result<bool, OracleError> {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("quant_manifest.json"), m.to_string()).unwrap();
    detect_pack(dir.path())
}

#[test]
fn detection_accepts_the_implemented_configuration_only() {
    let dir = tempfile::tempdir().unwrap();
    assert_eq!(detect_pack(dir.path()), Ok(false));
    assert_eq!(detect(&manifest(&|_| {})), Ok(true));
    let refused: [(&str, Value); 4] = [
        ("value_format", json!("int4")),
        ("block_size", json!(32)),
        ("scale_dtype", json!("F8_E8M0")),
        ("tensor_scale", json!(false)),
    ];
    for (field, value) in refused {
        let result = detect(&manifest(&|q| q[field] = value.clone()));
        assert!(
            matches!(result, Err(OracleError::InvalidConfig { field: f, .. }) if f == field),
            "{field}: {result:?}"
        );
    }
    let missing = detect(&manifest(&|q| {
        q.as_object_mut().unwrap().remove("block_size");
    }));
    assert!(matches!(
        missing,
        Err(OracleError::InvalidConfig {
            field: "block_size",
            ..
        })
    ));
    assert!(matches!(
        detect(&json!({})),
        Err(OracleError::InvalidConfig { .. })
    ));
    std::fs::write(dir.path().join("quant_manifest.json"), "{").unwrap();
    assert_eq!(
        detect_pack(dir.path()),
        Err(OracleError::Json {
            context: "quant manifest"
        })
    );
}

#[test]
fn e2m1_and_e4m3_tables() {
    let want = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (code, v) in want.iter().enumerate() {
        assert_eq!(e2m1(code as u8).to_bits(), f32::to_bits(*v), "code {code}");
    }
    assert_eq!(e4m3(0x00), 0.0);
    assert_eq!(e4m3(0x01), 2.0_f32.powi(-9)); // smallest subnormal
    assert_eq!(e4m3(0x07), 7.0 * 2.0_f32.powi(-9));
    assert_eq!(e4m3(0x08), 2.0_f32.powi(-6)); // smallest normal
    assert_eq!(e4m3(0x38), 1.0);
    assert_eq!(e4m3(0x3C), 1.5);
    assert_eq!(e4m3(0x7E), 448.0);
    assert_eq!(e4m3(0xB8), -1.0);
    assert!(e4m3(0x7F).is_nan() && e4m3(0xFF).is_nan());
}

/// One row of 16 columns: codes 6, -6, -0, -0.5, then twelve 1.0.
fn one_block(scale: u8, tensor_scale: f32) -> PackedMat {
    let mut codes = vec![0xF7, 0x98];
    codes.extend([0x22; 6]);
    PackedMat::new(1, 16, codes, vec![scale], tensor_scale).unwrap()
}

#[test]
fn decoded_is_code_times_rounded_effective_scale() {
    // scale 2^-9 * tensor scale 4 = 2^-7.
    let m = one_block(0x01, 4.0);
    let s = 2.0_f32.powi(-7);
    let mut want = vec![6.0 * s, -6.0 * s, -0.0, -0.5 * s];
    want.extend([s; 12]);
    let got = m.decoded();
    assert_eq!(got.len(), 16);
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.to_bits(), w.to_bits());
    }
    assert_eq!(got[0], 0.046875);
    // Subnormal scale 7 * 2^-9: the weight for code 1.0 is exactly that.
    assert_eq!(one_block(0x07, 1.0).decoded()[4], 0.013671875);
}

#[test]
fn product_of_one_block() {
    // p = 6 - 6 - 0 - 0.5 + 12 = 11.5; y = 2^-7 * 11.5 exactly.
    let y = one_block(0x01, 4.0).linear(&[1.0; 16], Precision::F32);
    assert_eq!(y, [0.08984375]);
    // x scales the products: x = 2 doubles the result.
    assert_eq!(
        one_block(0x01, 4.0).linear(&[2.0; 16], Precision::F32),
        [0.1796875]
    );
}

#[test]
fn lanes_are_blocks_modulo_eight_combined_as_a_tree() {
    // 9 blocks, unit scales; block b's only nonzero code is 1.0 at its first
    // column. p = [1, 2^24, 0 x6, 1]: lane 0 = 1 + 1, lane 1 = 2^24,
    // y = 2^24 + 2 (exact). A plain left-to-right chain over the blocks
    // would give 2^24 (1 + 2^24 rounds down, then + 1 rounds down again).
    let blocks = 9;
    let mut codes = vec![0_u8; blocks * 8];
    let mut x = vec![0.0_f32; blocks * 16];
    for (b, v) in [(0, 1.0), (1, 16_777_216.0), (8, 1.0)] {
        codes[b * 8] = 0x02;
        x[b * 16] = v;
    }
    let m = PackedMat::new(1, blocks * 16, codes, vec![0x38; blocks], 1.0).unwrap();
    assert_eq!(m.linear(&x, Precision::F32), [16_777_218.0]);
    assert_eq!((1.0_f32 + 16_777_216.0) + 1.0, 16_777_216.0);
}

#[test]
fn linear_rows_selects_rows_and_rounds_in_bf16_mode() {
    let a = one_block(0x01, 4.0);
    let mut codes = a.codes.clone();
    codes.extend(&a.codes);
    let m = PackedMat::new(2, 16, codes, vec![0x01, 0x38], 4.0).unwrap();
    let x = [1.0; 16];
    let both = m.linear(&x, Precision::F32);
    assert_eq!(m.linear_rows(1, 1, &x, Precision::F32), [both[1]]);
    // Row 1: scale 1.0 * 4 = 4; y = 4 * 11.5 = 46, bf16 keeps 46 (6 bits).
    assert_eq!(both, [0.08984375, 46.0]);
    let odd = PackedMat::new(1, 16, vec![0x22; 8], vec![0x38], 1.0).unwrap();
    // 16 * x with x = 1 + 3/512 needs 9 bits: bf16 rounds it up.
    let x = [1.0 + 3.0 / 512.0_f32; 16];
    assert_eq!(odd.linear(&x, Precision::F32), [16.09375]);
    assert_eq!(odd.linear(&x, Precision::Bf16), [16.125]);
}

#[test]
fn constructor_rejects_inconsistent_lengths() {
    let bad = |rows, cols, codes, scales| {
        PackedMat::new(rows, cols, vec![0; codes], vec![0; scales], 1.0)
    };
    assert!(bad(1, 16, 8, 1).is_ok());
    assert!(bad(1, 16, 7, 1).is_err());
    assert!(bad(1, 16, 8, 2).is_err());
    assert!(bad(1, 24, 12, 1).is_err());
}

fn pattern(len: usize, seed: usize) -> Vec<u8> {
    (0..len).map(|i| ((i * 7 + seed) % 251) as u8).collect()
}

fn write_pack(dir: &std::path::Path, scales_dtype: &'static str) -> String {
    let p = "model.language_model.layers.1.mlp.experts.";
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let specs = [
        TensorSpec::new(
            &format!("{p}gate_up_proj.qweight"),
            "U8",
            vec![3, 32, 8],
            pattern(3 * 32 * 8, 1),
        ),
        TensorSpec::new(
            &format!("{p}gate_up_proj.scales"),
            scales_dtype,
            vec![3, 32, 1],
            pattern(3 * 32, 2),
        ),
        TensorSpec::new(
            &format!("{p}gate_up_proj.tensor_scale"),
            "F32",
            vec![3],
            f32s(&[0.25, 0.5, 2.0]),
        ),
        TensorSpec::new(
            &format!("{p}down_proj.qweight"),
            "U8",
            vec![3, 16, 8],
            pattern(3 * 16 * 8, 3),
        ),
        TensorSpec::new(
            &format!("{p}down_proj.scales"),
            "F8_E4M3",
            vec![3, 16, 1],
            pattern(3 * 16, 4),
        ),
        TensorSpec::new(
            &format!("{p}down_proj.tensor_scale"),
            "F32",
            vec![3],
            f32s(&[1.0, 4.0, 8.0]),
        ),
    ];
    write_safetensors(&dir.join("experts-L01.safetensors"), &specs).unwrap();
    let map: serde_json::Map<String, Value> = specs
        .iter()
        .map(|s| (s.name.clone(), json!("experts-L01.safetensors")))
        .collect();
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        json!({"weight_map": map}).to_string(),
    )
    .unwrap();
    p.to_owned()
}

#[test]
fn load_packed_expert_reads_only_its_byte_ranges() {
    let dir = tempfile::tempdir().unwrap();
    write_pack(dir.path(), "F8_E4M3");
    let cfg = tiny_config(&|t| {
        t["hidden_size"] = json!(16);
        t["moe_intermediate_size"] = json!(16);
    });
    let ck = Checkpoint::open(dir.path()).unwrap();
    let e = load_packed_expert(&ck, &cfg, 1, 2).unwrap();
    let (ExpertMat::Packed(gu), ExpertMat::Packed(dn)) = (&e.gate_up, &e.down) else {
        panic!("packed expert expected")
    };
    assert_eq!((gu.rows, gu.cols, dn.rows, dn.cols), (32, 16, 16, 16));
    assert_eq!(gu.codes, pattern(3 * 32 * 8, 1)[2 * 256..]);
    assert_eq!(gu.scales, pattern(3 * 32, 2)[2 * 32..]);
    assert_eq!(gu.tensor_scale, 2.0);
    assert_eq!(dn.codes, pattern(3 * 16 * 8, 3)[2 * 128..]);
    assert_eq!(dn.scales, pattern(3 * 16, 4)[2 * 16..]);
    assert_eq!(dn.tensor_scale, 8.0);
}

#[test]
fn load_packed_expert_checks_dtypes() {
    let dir = tempfile::tempdir().unwrap();
    write_pack(dir.path(), "U8");
    let cfg = tiny_config(&|t| {
        t["hidden_size"] = json!(16);
        t["moe_intermediate_size"] = json!(16);
    });
    let ck = Checkpoint::open(dir.path()).unwrap();
    assert!(matches!(
        load_packed_expert(&ck, &cfg, 1, 0),
        Err(OracleError::DtypeMismatch { .. })
    ));
}
