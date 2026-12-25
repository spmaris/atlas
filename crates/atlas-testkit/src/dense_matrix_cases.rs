//! Matrix products and row lookups of GGUF Q8_0 weights, checked on any backend
//! against ggml's formula: an element is `code * f32(f16 scale)`.

use atlas_backend::{
    BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend,
    EmbeddingExecutionBackend, LinearExecutionBackend,
};
use atlas_core::{StoredDType, TokenId};

use crate::{
    gguf_writer::{dequantize_q8_0, f16_bits_to_f32},
    ok,
};

/// Reads the whole of an allocation.
pub type ReadAll<B> =
    fn(&B, &<B as DeviceMemoryBackend>::Allocation, u64) -> Result<Vec<u8>, BackendError>;

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    fn value(&mut self) -> f32 {
        ((self.next() % 2001) as f32 - 1000.0) / 333.0
    }
}

/// Q8_0 blocks as ggml stores them. Codes take all 256 values and scales run
/// from zero over F16 subnormals to large, of both signs.
fn blocks(rows: usize, columns: usize, random: &mut Random) -> Vec<u8> {
    let mut out = Vec::new();
    for block in 0..rows * columns / 32 {
        let scale = match block % 7 {
            0 => 0x0000,
            1 => 0x0001 + (random.next() % 0x3ff) as u16,
            2 => 0x8000 | (0x0400 + (random.next() % 0x3000) as u16),
            _ => 0x1400 + (random.next() % 0x1000) as u16,
        };
        out.extend(scale.to_le_bytes());
        out.extend((0..32).map(|at| (random.next() as u8).wrapping_add(at)));
    }
    out
}

/// The row order of [`StoredDType::Q8Block32`]: codes, then scales.
fn stored_rows(blocks: &[u8], columns: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(blocks.len());
    for row in blocks.chunks_exact(columns / 32 * 34) {
        for block in row.as_chunks::<34>().0 {
            out.extend(&block[2..]);
        }
        for block in row.as_chunks::<34>().0 {
            out.extend(&block[..2]);
        }
    }
    out
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn filled<B: DeviceMemoryBackend>(backend: &mut B, bytes: &[u8]) -> B::Allocation {
    let mut allocation = ok(backend.allocate_device_bytes(bytes.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut allocation, 0, bytes));
    allocation
}

/// Partial sums of `block` columns, scaled, added in order.
fn product(x: &[f32], weights: &[f32], block: usize, scales: Option<&[f32]>) -> Vec<f32> {
    weights
        .chunks_exact(x.len())
        .map(|row| {
            let mut sum = 0.0_f32;
            for (at, (x, w)) in x.chunks(block).zip(row.chunks(block)).enumerate() {
                let mut partial = 0.0_f32;
                for (x, w) in x.iter().zip(w) {
                    partial += x * w;
                }
                sum += scales.map_or(partial, |scales| partial * scales[at]);
            }
            sum
        })
        .collect()
}

/// Every type and both entry points; Q8_0 must equal F32 of the decoded values.
pub fn matrix_products_follow_the_formula<B: LinearExecutionBackend>(
    backend: &mut B,
    read: ReadAll<B>,
) {
    let mut random = Random(11);
    for (columns, rows) in [
        (32_usize, 1_usize),
        (96, 5),
        (128, 3),
        (160, 70),
        (1024, 300),
        (4096, 65),
    ] {
        let stored = blocks(rows, columns, &mut random);
        let decoded = dequantize_q8_0(&stored);
        let truncated: Vec<f32> = decoded
            .iter()
            .map(|v| f32::from_bits(v.to_bits() & 0xffff_0000))
            .collect();
        let bf16 = truncated
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let x: Vec<f32> = (0..columns).map(|_| random.value()).collect();
        let scales: Vec<f32> = (0..columns.div_ceil(32)).map(|_| random.value()).collect();
        for (dtype, weights, values) in [
            (
                StoredDType::Q8Block32,
                stored_rows(&stored, columns),
                &decoded,
            ),
            (StoredDType::F32, bytes(&decoded), &decoded),
            (StoredDType::Bf16, bf16, &truncated),
        ] {
            for (block, scaled) in [
                (128, None),
                (128, Some(&scales[..columns.div_ceil(128)])),
                (32, Some(&scales[..])),
            ] {
                let input = filled(backend, &bytes(&x));
                let weight = filled(backend, &weights);
                let factors = filled(backend, &bytes(&scales));
                let length = rows as u64 * 4;
                let mut output = ok(backend.allocate_device_bytes(length));
                ok(backend.wait());
                let input_view = ok(DeviceAllocationView::new(&input, 0, columns as u64 * 4));
                let weight_view = ok(DeviceAllocationView::new(&weight, 0, weights.len() as u64));
                let output_view = ok(DeviceAllocationViewMut::new(&mut output, 0, length));
                let (columns_u64, rows_u64) = (columns as u64, rows as u64);
                match scaled {
                    None => ok(backend.execute_linear_to_f32(
                        input_view,
                        weight_view,
                        columns_u64,
                        rows_u64,
                        dtype,
                        output_view,
                    )),
                    Some(scales) => ok(backend.execute_linear_with_activation_scales_to_f32(
                        input_view,
                        ok(DeviceAllocationView::new(
                            &factors,
                            0,
                            scales.len() as u64 * 4,
                        )),
                        weight_view,
                        block as u64,
                        columns_u64,
                        rows_u64,
                        dtype,
                        output_view,
                    )),
                }
                ok(backend.wait());
                assert_eq!(
                    ok(read(backend, &output, length)),
                    bytes(&product(&x, values, block, scaled)),
                    "{dtype:?} {rows}x{columns} block={block} scaled={}",
                    scaled.is_some()
                );
                for mut allocation in [input, weight, factors, output] {
                    ok(backend.release_device_allocation(&mut allocation));
                }
            }
        }
    }
}

/// Every code value under every kind of scale, read back as embedding rows.
pub fn rows_decode_by_the_formula<B: EmbeddingExecutionBackend>(backend: &mut B, read: ReadAll<B>) {
    // 16 rows of 256 columns: row `r` has all codes, with 8 scales of its own.
    const ROWS: usize = 16;
    const COLUMNS: usize = 256;
    let edges = [
        0x0000_u16, 0x8000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x7bff, 0xfbff,
    ];
    let mut stored = Vec::new();
    let mut expected = Vec::new();
    for row in 0..ROWS {
        for block in 0..COLUMNS / 32 {
            let scale = edges[(row + block) % 8] ^ if row >= 8 { 0x0155 } else { 0 };
            // 0x7bff ^ 0x155 and its like stay finite.
            stored.extend(scale.to_le_bytes());
            for at in 0..32 {
                let code = (block * 32 + at) as u8;
                stored.push(code);
                expected.push(f32::from(code.cast_signed()) * f16_bits_to_f32(scale));
            }
        }
    }
    let table = stored_rows(&stored, COLUMNS);
    let weights = filled(backend, &table);
    let length = COLUMNS as u64 * 4;
    for row in 0..ROWS {
        let mut output = ok(backend.allocate_device_bytes(length));
        ok(backend.wait());
        ok(backend.execute_embedding_to_f32(
            ok(DeviceAllocationView::new(&weights, 0, table.len() as u64)),
            &[ROWS as u64, COLUMNS as u64],
            StoredDType::Q8Block32,
            TokenId::new(row as u64),
            ok(DeviceAllocationViewMut::new(&mut output, 0, length)),
        ));
        ok(backend.wait());
        assert_eq!(
            ok(read(backend, &output, length)),
            bytes(&expected[row * COLUMNS..][..COLUMNS]),
            "row {row}"
        );
        ok(backend.release_device_allocation(&mut output));
    }
}

/// Columns that do not fill whole blocks are refused before any work.
pub fn partial_blocks_are_refused<B: LinearExecutionBackend>(backend: &mut B) {
    let input = filled(backend, &[0; 33 * 4]);
    let weights = filled(backend, &[0; 40]);
    let mut output = ok(backend.allocate_device_bytes(4));
    ok(backend.wait());
    let result = backend.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 33 * 4)),
        ok(DeviceAllocationView::new(&weights, 0, 36)),
        33,
        1,
        StoredDType::Q8Block32,
        ok(DeviceAllocationViewMut::new(&mut output, 0, 4)),
    );
    assert!(
        matches!(
            result,
            Err(BackendError::PartialQuantizedBlock { columns: 33 })
        ),
        "{result:?}"
    );
}
