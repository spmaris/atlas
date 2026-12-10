//! Acceptance of the 4-bit expert pack reader: `PackedMat::decoded()` must be
//! bit-equal to the independent Python decoder (`pack_reader.py`). Ignored by
//! default; needs `ATLAS_QWEN4_Q4_DUMP`, a directory written by `q4_dump.py`
//! (`listing.txt` plus `LNN_ENNN_{gate_up,down}.f32`). The pack is
//! `ATLAS_QWEN4_Q4_ROOT` or `models/Qwen4-35B-A3B-OBLITERATED-q4` in the repo.
use std::path::{Path, PathBuf};

use atlas_oracle::qwen4::Qwen4Config;
use atlas_oracle::qwen4::moe::ExpertMat;
use atlas_oracle::qwen4::packed::{detect_pack, load_packed_expert};
use atlas_oracle::safetensors::Checkpoint;

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read dump");
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[test]
#[ignore = "needs the real 4-bit pack and the Python dump"]
fn decoded_experts_equal_the_python_decode_bit_for_bit() {
    let dump = PathBuf::from(
        std::env::var("ATLAS_QWEN4_Q4_DUMP").expect("ATLAS_QWEN4_Q4_DUMP must be set"),
    );
    let root = std::env::var("ATLAS_QWEN4_Q4_ROOT").map_or_else(
        |_| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-OBLITERATED-q4"),
        PathBuf::from,
    );
    assert!(detect_pack(&root).expect("manifest"), "no quant manifest");
    let cfg = Qwen4Config::from_json(
        &std::fs::read_to_string(root.join("config.json")).expect("config.json"),
    )
    .expect("config");
    let ck = Checkpoint::open(&root).expect("open pack");
    let listing = std::fs::read_to_string(dump.join("listing.txt")).expect("listing");
    let mut checked = 0;
    for line in listing.lines() {
        let mut ids = line.split_whitespace().map(|v| v.parse::<usize>().unwrap());
        let (layer, e) = (ids.next().unwrap(), ids.next().unwrap());
        let expert = load_packed_expert(&ck, &cfg, layer, e).expect("load expert");
        for (which, mat) in [("gate_up", &expert.gate_up), ("down", &expert.down)] {
            let ExpertMat::Packed(mat) = mat else {
                panic!("packed expert expected")
            };
            let want = read_f32(&dump.join(format!("L{layer:02}_E{e:03}_{which}.f32")));
            let got = mat.decoded();
            assert_eq!(got.len(), want.len(), "L{layer} E{e} {which} length");
            let bad = got
                .iter()
                .zip(&want)
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            assert_eq!(bad, 0, "L{layer} E{e} {which}: {bad} weights differ");
            checked += 1;
        }
    }
    assert!(checked >= 12, "only {checked} matrices checked");
    println!("{checked} matrices bit-equal");
}
