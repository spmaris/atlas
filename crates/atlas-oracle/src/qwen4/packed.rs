//! 4-bit routed-expert pack (`qwen4-q4/v1`, configuration `nvfp4_b16_e4m3t`):
//! manifest detection, the packed matrix and its product, and the expert
//! reader. Only expert matrices are packed; everything else stays bf16.
use std::path::Path;

use super::config::Qwen4Config;
use super::math::Precision;
use super::moe::{ExpertMat, ExpertWeights};
use super::weights::PREFIX;
use crate::error::OracleError;
use crate::safetensors::Checkpoint;

pub const MANIFEST_FILE: &str = "quant_manifest.json";
/// Input columns sharing one E4M3 scale.
pub const BLOCK: usize = 16;
/// Independent accumulators of the product; block `b` feeds lane `b % LANES`.
pub const LANES: usize = 8;

/// E2M1 magnitudes, indexed by the low three bits of a code.
const E2M1_MAGNITUDE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Value of a 4-bit E2M1 code: bit 3 is the sign.
pub fn e2m1(code: u8) -> f32 {
    let magnitude = E2M1_MAGNITUDE[usize::from(code & 7)];
    if code & 8 != 0 { -magnitude } else { magnitude }
}

/// OCP FP8 E4M3FN byte as f32: bias 7, exponent 0 is subnormal
/// (`m/8 * 2^-6`), 0x7F and 0xFF are NaN. Exact in f32.
pub fn e4m3(byte: u8) -> f32 {
    let exponent = u32::from((byte >> 3) & 15);
    let mantissa = u32::from(byte & 7);
    let magnitude = if exponent == 15 && mantissa == 7 {
        f32::NAN
    } else if exponent == 0 {
        mantissa as f32 * f32::from_bits((127 - 9) << 23)
    } else {
        f32::from_bits(((exponent + 120) << 23) | (mantissa << 20))
    };
    if byte & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// True when the checkpoint root holds `quant_manifest.json`; the manifest is
/// then validated and anything but the implemented configuration is refused.
pub fn detect_pack(root: &Path) -> Result<bool, OracleError> {
    let text = match std::fs::read_to_string(root.join(MANIFEST_FILE)) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(OracleError::io("read quant manifest", &error)),
    };
    let value: serde_json::Value = match serde_json::from_str(&text) {
        Ok(value) => value,
        Err(_) => {
            return Err(OracleError::Json {
                context: "quant manifest",
            });
        }
    };
    let quant = value.get("quantization");
    let field = |name: &'static str| {
        quant
            .and_then(|q| q.get(name))
            .ok_or(OracleError::InvalidConfig {
                field: name,
                reason: "missing from the quant manifest",
            })
    };
    let require = |ok: bool, name: &'static str, reason: &'static str| {
        if ok {
            Ok(())
        } else {
            Err(OracleError::InvalidConfig {
                field: name,
                reason,
            })
        }
    };
    require(
        field("value_format")?.as_str() == Some("e2m1"),
        "value_format",
        "only e2m1 is implemented",
    )?;
    require(
        field("block_size")?.as_u64() == Some(BLOCK as u64),
        "block_size",
        "only 16 is implemented",
    )?;
    require(
        field("scale_dtype")?.as_str() == Some("F8_E4M3"),
        "scale_dtype",
        "only F8_E4M3 is implemented",
    )?;
    require(
        field("tensor_scale")?.as_bool() == Some(true),
        "tensor_scale",
        "a per-expert tensor scale is required",
    )?;
    Ok(true)
}

/// A `rows x cols` weight matrix of E2M1 codes with one E4M3 scale per
/// 16 input columns and one f32 tensor scale.
///
/// ## The product (single shared definition)
///
/// The oracle, the CPU kernel and the HIP kernel all implement exactly this
/// and are bit-equal; it is chosen for GPU speed, not to match the Python
/// reference bit for bit. For output row `n` and activations `x`:
/// - `s_eff[n,b] = fl32(E4M3[scale[n,b]] * tensor_scale)`
/// - `p[n,b]` = left-to-right f32 sum, starting at `+0.0`, of
///   `E2M1[code[n,k]] * x[k]` over the 16 columns `k` of block `b`
///   (each product is exact for bf16 activations)
/// - eight lane accumulators start at `+0.0`; for increasing `b`, lane
///   `j = b % 8` does `a_j = a_j + fl32(s_eff[n,b] * p[n,b])` (separate
///   multiply and add, no FMA)
/// - `y[n] = ((a0+a1)+(a2+a3)) + ((a4+a5)+(a6+a7))`, then `mode.r(y)`.
#[derive(Debug, Clone)]
pub struct PackedMat {
    pub rows: usize,
    pub cols: usize,
    /// `rows * cols / 2` bytes; byte `j` of a row holds columns `2j` (low
    /// nibble) and `2j + 1` (high nibble).
    pub codes: Vec<u8>,
    /// E4M3 bytes, `rows * cols / 16`, row-major.
    pub scales: Vec<u8>,
    pub tensor_scale: f32,
}

impl PackedMat {
    pub fn new(
        rows: usize,
        cols: usize,
        codes: Vec<u8>,
        scales: Vec<u8>,
        tensor_scale: f32,
    ) -> Result<Self, OracleError> {
        if !cols.is_multiple_of(BLOCK)
            || codes.len() != rows * cols / 2
            || scales.len() != rows * cols / BLOCK
        {
            return Err(OracleError::InvalidShape {
                what: "packed matrix codes or scales length",
            });
        }
        Ok(Self {
            rows,
            cols,
            codes,
            scales,
            tensor_scale,
        })
    }

    fn row_codes(&self, n: usize) -> &[u8] {
        &self.codes[n * self.cols / 2..(n + 1) * self.cols / 2]
    }

    fn row_scales(&self, n: usize) -> &[u8] {
        let blocks = self.cols / BLOCK;
        &self.scales[n * blocks..(n + 1) * blocks]
    }

    /// `E2M1[code] * s_eff` per weight, row-major `rows * cols` (the
    /// reference decode: the scale product is rounded to f32 first).
    pub fn decoded(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for n in 0..self.rows {
            let codes = self.row_codes(n);
            for (b, scale) in self.row_scales(n).iter().enumerate() {
                let s_eff = e4m3(*scale) * self.tensor_scale;
                for k in b * BLOCK..(b + 1) * BLOCK {
                    out.push(e2m1(nibble(codes, k)) * s_eff);
                }
            }
        }
        out
    }

    /// Rows `[row0, row0 + rows)` of the product with `x`, rounded by `mode`.
    pub fn linear_rows(&self, row0: usize, rows: usize, x: &[f32], mode: Precision) -> Vec<f32> {
        assert_eq!(x.len(), self.cols, "mat-vec input length");
        assert!(row0 + rows <= self.rows, "mat-vec row range");
        (row0..row0 + rows)
            .map(|n| mode.r(self.row_product(n, x)))
            .collect()
    }

    pub fn linear(&self, x: &[f32], mode: Precision) -> Vec<f32> {
        self.linear_rows(0, self.rows, x, mode)
    }

    fn row_product(&self, n: usize, x: &[f32]) -> f32 {
        let codes = self.row_codes(n);
        let mut lanes = [0.0_f32; LANES];
        for (b, scale) in self.row_scales(n).iter().enumerate() {
            let s_eff = e4m3(*scale) * self.tensor_scale;
            let mut p = 0.0_f32;
            for (i, xv) in x[b * BLOCK..(b + 1) * BLOCK].iter().enumerate() {
                p += e2m1(nibble(codes, b * BLOCK + i)) * xv;
            }
            let lane = &mut lanes[b % LANES];
            *lane += s_eff * p;
        }
        ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
    }
}

fn nibble(row: &[u8], k: usize) -> u8 {
    let byte = row[k / 2];
    if k.is_multiple_of(2) {
        byte & 15
    } else {
        byte >> 4
    }
}

fn load_packed_mat(
    ck: &Checkpoint,
    stem: &str,
    experts: usize,
    e: usize,
    rows: usize,
    cols: usize,
) -> Result<PackedMat, OracleError> {
    let codes_name = format!("{stem}.qweight");
    let scales_name = format!("{stem}.scales");
    let ts_name = format!("{stem}.tensor_scale");
    ck.expect(&codes_name, &["U8"], &[experts, rows, cols / 2])?;
    ck.expect(&scales_name, &["F8_E4M3"], &[experts, rows, cols / BLOCK])?;
    ck.expect(&ts_name, &["F32"], &[experts])?;
    let code_len = rows * cols / 2;
    let scale_len = rows * cols / BLOCK;
    let codes = ck.read(&codes_name, (e * code_len) as u64, code_len)?;
    let scales = ck.read(&scales_name, (e * scale_len) as u64, scale_len)?;
    let ts = ck.read(&ts_name, (e * 4) as u64, 4)?;
    let tensor_scale = f32::from_le_bytes([ts[0], ts[1], ts[2], ts[3]]);
    PackedMat::new(rows, cols, codes, scales, tensor_scale)
}

/// Expert `e` of a layer from the pack: byte sub-ranges of the six tensors.
pub fn load_packed_expert(
    ck: &Checkpoint,
    cfg: &Qwen4Config,
    layer: usize,
    e: usize,
) -> Result<ExpertWeights, OracleError> {
    let base = format!("{PREFIX}layers.{layer}.mlp.experts.");
    let (hidden, inter, experts) = (cfg.hidden, cfg.moe_inter, cfg.experts);
    let gate_up = load_packed_mat(
        ck,
        &format!("{base}gate_up_proj"),
        experts,
        e,
        2 * inter,
        hidden,
    )?;
    let down = load_packed_mat(ck, &format!("{base}down_proj"), experts, e, hidden, inter)?;
    Ok(ExpertWeights {
        gate_up: ExpertMat::Packed(gate_up),
        down: ExpertMat::Packed(down),
    })
}
