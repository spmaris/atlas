//! Minimal .npy reader and env helpers shared by the Qwen4 real-checkpoint tests.
#![allow(dead_code)]
use std::path::{Path, PathBuf};

pub enum Npy {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

pub fn read_npy(path: &Path) -> Npy {
    let bytes = std::fs::read(path).expect("read npy");
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let (header_len, data_start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
    };
    let header = std::str::from_utf8(&bytes[data_start..data_start + header_len]).expect("header");
    assert!(
        header.contains("False"),
        "fortran order is not supported: {header}"
    );
    let data = &bytes[data_start + header_len..];
    if header.contains("<f4") {
        Npy::F32(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect(),
        )
    } else if header.contains("<i4") {
        Npy::I32(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_le_bytes(*b))
                .collect(),
        )
    } else {
        panic!("unsupported npy dtype: {header}");
    }
}

pub fn env_path(var: &str) -> PathBuf {
    PathBuf::from(std::env::var(var).unwrap_or_else(|_| panic!("{var} must be set")))
}
