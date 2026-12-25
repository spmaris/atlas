use atlas_testkit::gguf_writer::{dequantize_q8_0, mxfp4_blocks};

use super::*;

/// Every code value at every position of a block, with neighbours that differ
/// from it, against a restatement of ggml's `block_mxfp4` definition.
#[test]
fn every_mxfp4_code_value_reaches_its_place_from_every_position() {
    for position in 0..32_usize {
        for value in 0..16_u8 {
            for background in [0_u8, 15, 5, 10] {
                let mut elements = [background; 32];
                elements[position] = value;
                let mut block = [0_u8; MXFP4_BLOCK_BYTES];
                block[0] = 0xA5;
                for j in 0..16 {
                    block[1 + j] = elements[j] | (elements[j + 16] << 4);
                }
                let mut codes = [0_u8; MXFP4_CODE_BYTES];
                extract_mxfp4_codes(&block, &mut codes);
                for (index, element) in elements.iter().enumerate() {
                    let stored = (codes[index / 2] >> (4 * (index % 2))) & 15;
                    assert_eq!(stored, *element, "position {position} value {value}");
                }
                let mut scale = [0_u8];
                extract_mxfp4_scales(&block, &mut scale);
                assert_eq!(scale, [0xA5]);
            }
        }
    }
}

/// All pairs of code values in all pairs of nibbles that share a byte before
/// or after the move.
#[test]
fn every_byte_value_survives_in_every_byte_of_a_block() {
    for byte in 0..MXFP4_CODE_BYTES {
        for value in 0..=u8::MAX {
            let mut codes = [0x3C_u8; MXFP4_CODE_BYTES];
            codes[byte] = value;
            let block = mxfp4_blocks(&codes, &[value]);
            let mut moved = [0_u8; MXFP4_CODE_BYTES];
            extract_mxfp4_codes(&block, &mut moved);
            assert_eq!(moved, codes);
        }
    }
}

#[test]
fn blocks_keep_their_order() {
    let codes: Vec<u8> = (0..160_u32).map(|i| (i * 37 % 251) as u8).collect();
    let scales: Vec<u8> = (0..10).map(|i| 100 + i).collect();
    let blocks = mxfp4_blocks(&codes, &scales);
    let mut moved = vec![0; codes.len()];
    let mut read_scales = vec![0; scales.len()];
    extract_mxfp4_codes(&blocks, &mut moved);
    extract_mxfp4_scales(&blocks, &mut read_scales);
    assert_eq!((moved, read_scales), (codes, scales));
}

#[test]
fn q8_rows_hold_codes_then_scales() {
    // Two rows of two blocks; every byte is distinct.
    let blocks: Vec<u8> = (0..136).collect();
    let mut rows = vec![0; 136];
    split_q8_rows(&blocks, 2, &mut rows);
    let expected: Vec<u8> = [0_u8, 68]
        .into_iter()
        .flat_map(|row| {
            (row + 2..row + 34)
                .chain(row + 36..row + 68)
                .chain([row, row + 1, row + 34, row + 35])
        })
        .collect();
    assert_eq!(rows, expected);
}

#[test]
fn i32_values_keep_their_sign() {
    let mut target = [0; 24];
    let source: Vec<u8> = [7_i32, -1, i32::MIN]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    widen_i32(&source, &mut target);
    let expected: Vec<u8> = [7_i64, -1, i64::from(i32::MIN)]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    assert_eq!(target.as_slice(), expected);
}

/// Prints the CPU cost of rearranging one V4 expert (13.6 MB).
#[test]
#[ignore = "timing, run in release"]
fn rearranging_an_expert_timing() {
    let blocks = vec![0x5A_u8; 3 * 4096 * 2048 / 32 * MXFP4_BLOCK_BYTES];
    let mut codes = vec![0; 3 * 4096 * 2048 / 2];
    let mut scales = vec![0; 3 * 4096 * 2048 / 32];
    for _ in 0..5 {
        let started = std::time::Instant::now();
        extract_mxfp4_codes(&blocks, &mut codes);
        extract_mxfp4_scales(&blocks, &mut scales);
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "{:.3} ms, {:.1} GB/s on one thread",
            seconds * 1e3,
            blocks.len() as f64 / seconds / 1e9
        );
    }
}

/// Every finite scale pattern with codes that cover the whole range.
#[test]
fn q8_values_are_those_of_ggmls_formula() {
    for scale in (0..=u16::MAX).filter(|bits| bits >> 10 & 31 != 31) {
        let mut block = [0_u8; Q8_BLOCK];
        block[..2].copy_from_slice(&scale.to_le_bytes());
        for (index, code) in block[2..].iter_mut().enumerate() {
            *code = (index * 8) as u8 + (scale % 8) as u8;
        }
        let mut values = [0_u8; Q8_COLUMNS * 4];
        decode_q8_blocks(&block, &mut values);
        let expected: Vec<u8> = dequantize_q8_0(&block)
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(values[..], expected[..], "scale {scale:#06x}");
    }
}
