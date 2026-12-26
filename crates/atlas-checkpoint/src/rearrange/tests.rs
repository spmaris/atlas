use atlas_testkit::gguf_writer::{dequantize_q5_k, dequantize_q8_0, mxfp4_blocks, quantize_q5_k};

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

/// The rearranging written as arithmetic on one 128-bit number, the form this
/// module used before it worked on byte pairs.
fn reorder_as_one_number(block: &[u8]) -> Vec<u8> {
    let packed = (0..16).fold(0_u128, |all, j| all | u128::from(block[1 + j]) << (8 * j));
    let code = |j: usize| match j {
        0..16 => (packed >> (8 * j)) as u8 & 15,
        _ => (packed >> (8 * (j - 16) + 4)) as u8 & 15,
    };
    (0..16)
        .map(|i| code(2 * i) | code(2 * i + 1) << 4)
        .collect()
}

/// One pass writes what two passes wrote, for any bytes and any number of
/// blocks, and leaves bytes past the last whole block alone.
#[test]
fn one_pass_equals_two_passes_on_random_blocks() {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    for count in [0, 1, 2, 7, 64, 1001] {
        let blocks: Vec<u8> = (0..count * MXFP4_BLOCK_BYTES)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect();
        let (mut codes, mut scales) = (vec![0xEE; count * 16 + 3], vec![0xEE; count]);
        extract_mxfp4_codes(&blocks, &mut codes);
        extract_mxfp4_scales(&blocks, &mut scales);
        let (mut pair_codes, mut pair_scales) = (vec![0xEE; count * 16 + 3], vec![0xEE; count]);
        extract_mxfp4_pair(&blocks, &mut pair_codes, &mut pair_scales);
        assert_eq!((&pair_codes, &pair_scales), (&codes, &scales), "{count}");
        let numbers = blocks.chunks(MXFP4_BLOCK_BYTES);
        let mut expected: Vec<u8> = numbers.flat_map(reorder_as_one_number).collect();
        expected.extend([0xEE; 3]);
        assert_eq!(codes, expected, "{count}");
    }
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
        extract_mxfp4_pair(&blocks, &mut codes, &mut scales);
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

/// splitmix64, as in the script that made the digests below.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Blocks of random bits; infinite and undefined factors become finite.
fn random_q5_k_blocks() -> Vec<u8> {
    let mut random = Random(0x5eed_0005);
    let mut blocks = Vec::new();
    for _ in 0..1024 {
        let mut block: Vec<u8> = (0..22).flat_map(|_| random.next().to_le_bytes()).collect();
        for at in [1, 3] {
            if block[at] >> 2 & 31 == 31 {
                block[at] &= 0xBF;
            }
        }
        blocks.extend(block);
    }
    blocks
}

/// Zeros of both signs, subnormal, smallest, unit and largest factors in all
/// pairs, with scales and codes at their limits and in patterns.
fn edge_q5_k_blocks() -> Vec<u8> {
    const FACTORS: [u16; 10] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF,
    ];
    let mut blocks = Vec::new();
    for scale in FACTORS {
        for minimum in FACTORS {
            for fill in [0x00, 0xFF, 0x55, 0xAA, 0x3F, 0xC0] {
                blocks.extend(scale.to_le_bytes());
                blocks.extend(minimum.to_le_bytes());
                blocks.extend([fill; 172]);
            }
        }
    }
    blocks
}

fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |digest, byte| {
        (digest ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The digests are those of the values that `dequantize_row_q5_K` of ggml's own
/// library (llama.cpp ca6e2e46) gives for the same blocks.
#[test]
fn q5_k_values_are_bit_for_bit_those_of_ggmls_library() {
    for (blocks, count, expected) in [
        (random_q5_k_blocks(), 1024, 0x87ef_2b01_0f87_3730_u64),
        (edge_q5_k_blocks(), 600, 0x419b_127a_0af4_e0e5),
    ] {
        assert_eq!(blocks.len(), count * Q5_K_BLOCK_BYTES);
        let mut values = vec![0; count * Q5_K_COLUMNS * 4];
        decode_q5_k_blocks(&blocks, &mut values);
        assert_eq!(digest(&values), expected);
        // The fixtures of other crates rely on the restated formula.
        let restated: Vec<u8> = (dequantize_q5_k(&blocks).iter())
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(digest(&restated), expected);
    }
}

#[test]
fn the_test_encoder_of_q5_k_stays_near_its_values() {
    let mut random = Random(7);
    let values: Vec<f32> = (0..1024)
        .map(|_| (random.next() >> 40) as f32 / 8_388_608.0 - 1.0)
        .collect();
    let decoded = dequantize_q5_k(&quantize_q5_k(&values));
    for (value, decoded) in values.iter().zip(&decoded) {
        assert!((value - decoded).abs() < 0.06, "{value} became {decoded}");
    }
}
