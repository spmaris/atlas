//! Writes GGUF files for tests. It is independent of the reader: layouts come
//! from `ggml/include/gguf.h` and `ggml-common.h`.

#[derive(Clone, Debug)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Text(String),
    U64(u64),
    I64(i64),
    F64(f64),
    /// Element type id and elements; the id is written even for no elements.
    Array(u32, Vec<MetaValue>),
}

impl MetaValue {
    pub fn text(value: &str) -> Self {
        Self::Text(value.to_owned())
    }

    fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::Text(_) => 8,
            Self::Array(..) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::U8(value) => out.push(*value),
            Self::I8(value) => out.extend(value.to_le_bytes()),
            Self::U16(value) => out.extend(value.to_le_bytes()),
            Self::I16(value) => out.extend(value.to_le_bytes()),
            Self::U32(value) => out.extend(value.to_le_bytes()),
            Self::I32(value) => out.extend(value.to_le_bytes()),
            Self::F32(value) => out.extend(value.to_le_bytes()),
            Self::Bool(value) => out.push(u8::from(*value)),
            Self::Text(value) => write_text(value, out),
            Self::U64(value) => out.extend(value.to_le_bytes()),
            Self::I64(value) => out.extend(value.to_le_bytes()),
            Self::F64(value) => out.extend(value.to_le_bytes()),
            Self::Array(type_id, values) => {
                out.extend(type_id.to_le_bytes());
                out.extend((values.len() as u64).to_le_bytes());
                for value in values {
                    value.write(out);
                }
            }
        }
    }
}

fn write_text(value: &str, out: &mut Vec<u8>) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}

pub const F32: u32 = 0;
pub const Q8_0: u32 = 8;
pub const Q5_K: u32 = 13;
pub const I32: u32 = 26;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;

#[derive(Clone, Debug)]
pub struct WrittenTensor {
    pub name: String,
    pub type_id: u32,
    /// Row-major; written reversed, as ggml orders dimensions.
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

/// One GGUF file. Offsets are laid out in tensor order.
#[derive(Clone, Debug)]
pub struct GgufWriter {
    pub version: u32,
    pub metadata: Vec<(String, MetaValue)>,
    pub tensors: Vec<WrittenTensor>,
    pub alignment: usize,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self {
            version: 3,
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }
}

impl GgufWriter {
    #[must_use]
    pub fn with(mut self, key: &str, value: MetaValue) -> Self {
        self.metadata.push((key.to_owned(), value));
        self
    }

    #[must_use]
    pub fn with_alignment(mut self, alignment: u32) -> Self {
        self.alignment = alignment as usize;
        self.with("general.alignment", MetaValue::U32(alignment))
    }

    #[must_use]
    pub fn tensor(mut self, name: &str, type_id: u32, shape: &[u64], bytes: Vec<u8>) -> Self {
        self.tensors.push(WrittenTensor {
            name: name.to_owned(),
            type_id,
            shape: shape.to_vec(),
            bytes,
        });
        self
    }

    #[must_use]
    pub fn build(&self) -> Vec<u8> {
        let mut offset = 0_usize;
        let offsets: Vec<u64> = self
            .tensors
            .iter()
            .map(|tensor| {
                let start = offset;
                offset = (offset + tensor.bytes.len()).next_multiple_of(self.alignment);
                start as u64
            })
            .collect();
        self.build_with_offsets(&offsets)
    }

    /// `build` with the directory offsets replaced; the data stays where
    /// `build` puts it.
    #[must_use]
    pub fn build_with_offsets(&self, offsets: &[u64]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(self.version.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            write_text(key, &mut out);
            out.extend(value.type_id().to_le_bytes());
            value.write(&mut out);
        }
        for (tensor, offset) in self.tensors.iter().zip(offsets) {
            write_text(&tensor.name, &mut out);
            out.extend((tensor.shape.len() as u32).to_le_bytes());
            for dimension in tensor.shape.iter().rev() {
                out.extend(dimension.to_le_bytes());
            }
            out.extend(tensor.type_id.to_le_bytes());
            out.extend(offset.to_le_bytes());
        }
        for tensor in &self.tensors {
            out.resize(out.len().next_multiple_of(self.alignment), 0);
            out.extend(&tensor.bytes);
        }
        out
    }
}

/// ggml's `block_mxfp4` stream for rows of packed codes (element `2i` in the
/// low nibble of byte `i`) and one scale byte per 32 elements.
#[must_use]
pub fn mxfp4_blocks(codes: &[u8], scales: &[u8]) -> Vec<u8> {
    assert_eq!(codes.len(), scales.len() * 16);
    let mut out = Vec::with_capacity(scales.len() * 17);
    for (codes, scale) in codes.as_chunks::<16>().0.iter().zip(scales) {
        let element = |index: usize| (codes[index / 2] >> (4 * (index % 2))) & 0x0f;
        out.push(*scale);
        out.extend((0..16).map(|j| element(j) | (element(j + 16) << 4)));
    }
    out
}

/// ggml's `dequantize_row_mxfp4`, restated: doubled code values times half of
/// the scale.
#[must_use]
pub fn dequantize_mxfp4(blocks: &[u8]) -> Vec<f32> {
    const DOUBLED: [f32; 16] = [
        0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
    ];
    let mut out = Vec::new();
    for block in blocks.as_chunks::<17>().0 {
        let half = 2.0_f64.powi(i32::from(block[0]) - 128) as f32;
        out.extend((0..16).map(|j| DOUBLED[usize::from(block[1 + j] & 15)] * half));
        out.extend((0..16).map(|j| DOUBLED[usize::from(block[1 + j] >> 4)] * half));
    }
    out
}

/// ggml's reference Q8_0 quantisation of whole blocks: scale `max / 127` as
/// F16, codes rounded half away from zero.
#[must_use]
pub fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.as_chunks::<32>().0 {
        let largest = block.iter().fold(0.0_f32, |m, value| m.max(value.abs()));
        let scale = largest / 127.0;
        let inverse = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        out.extend(f32_to_f16_bits(scale).to_le_bytes());
        out.extend(
            block
                .iter()
                .map(|value| ((value * inverse).round() as i8).to_le_bytes()[0]),
        );
    }
    out
}

/// ggml's `dequantize_row_q8_0`.
#[must_use]
pub fn dequantize_q8_0(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for block in blocks.as_chunks::<34>().0 {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        out.extend(
            block[2..]
                .iter()
                .map(|code| f32::from(i8::from_le_bytes([*code])) * scale),
        );
    }
    out
}

const Q5_K_BLOCK: usize = 176;

/// ggml's `get_scale_min_k4`: the six-bit scale and minimum of group `j`.
fn q5_k_scale_and_minimum(packed: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        (
            (packed[j + 4] & 15) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
        )
    }
}

/// ggml's `dequantize_row_q5_K`.
#[must_use]
pub fn dequantize_q5_k(blocks: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for block in blocks.as_chunks::<Q5_K_BLOCK>().0 {
        let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let minimum = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let (packed, high, low) = (&block[4..16], &block[16..48], &block[48..]);
        for at in 0..256 {
            let (group, l) = (at / 32, at % 32);
            let (s, m) = q5_k_scale_and_minimum(packed, group);
            let nibble = low[at / 64 * 32 + l] >> (4 * (group % 2)) & 15;
            let code = nibble + 16 * (high[l] >> group & 1);
            out.push(scale * f32::from(s) * f32::from(code) - minimum * f32::from(m));
        }
    }
    out
}

/// Q5_K blocks near `values`: each group of 32 gets the scale and minimum of
/// its range. ggml searches for better ones; only the format matters here.
#[must_use]
pub fn quantize_q5_k(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 256, 0);
    let mut out = Vec::with_capacity(values.len() / 256 * Q5_K_BLOCK);
    for block in values.as_chunks::<256>().0 {
        let ranges: Vec<(f32, f32)> = block
            .as_chunks::<32>()
            .0
            .iter()
            .map(|group| {
                let lowest = group.iter().fold(0.0_f32, |m, value| m.min(*value));
                let highest = group.iter().fold(lowest, |m, value| m.max(*value));
                ((highest - lowest) / 31.0, -lowest)
            })
            .collect();
        let top = |pick: fn(&(f32, f32)) -> f32| ranges.iter().map(pick).fold(0.0, f32::max);
        let factors = [
            f32_to_f16_bits(top(|r| r.0) / 63.0),
            f32_to_f16_bits(top(|r| r.1) / 63.0),
        ];
        let [scale, minimum] = factors.map(f16_bits_to_f32);
        let six_bits = |value: f32, factor: f32| {
            if factor == 0.0 {
                0
            } else {
                (value / factor).round().clamp(0.0, 63.0) as u8
            }
        };
        let (mut packed, mut high, mut low) = ([0_u8; 12], [0_u8; 32], [0_u8; 128]);
        for (j, range) in ranges.iter().enumerate() {
            let (s, m) = (six_bits(range.0, scale), six_bits(range.1, minimum));
            if j < 4 {
                packed[j] |= s;
                packed[j + 4] |= m;
            } else {
                packed[j + 4] = (s & 15) | (m & 15) << 4;
                packed[j - 4] |= (s >> 4) << 6;
                packed[j] |= (m >> 4) << 6;
            }
            let (step, shift) = (scale * f32::from(s), minimum * f32::from(m));
            for l in 0..32 {
                let code = if step == 0.0 {
                    0
                } else {
                    ((block[j * 32 + l] + shift) / step)
                        .round()
                        .clamp(0.0, 31.0) as u8
                };
                low[j / 2 * 32 + l] |= (code & 15) << (4 * (j % 2));
                high[l] |= (code >> 4) << j;
            }
        }
        for factor in factors {
            out.extend(factor.to_le_bytes());
        }
        out.extend(packed);
        out.extend(high);
        out.extend(low);
    }
    out
}

/// Exact value of a finite F16 bit pattern.
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
    let exponent = i32::from(bits >> 10 & 31);
    let mantissa = f64::from(bits & 1023);
    let magnitude = if exponent == 31 {
        if mantissa == 0.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if exponent == 0 {
        mantissa * 2.0_f64.powi(-24)
    } else {
        (1024.0 + mantissa) * 2.0_f64.powi(exponent - 25)
    };
    (sign * magnitude) as f32
}

/// The F16 bit pattern nearest to a non-negative value, ties to even.
fn f32_to_f16_bits(value: f32) -> u16 {
    assert!((0.0..65504.0).contains(&value));
    let value = f64::from(value);
    let mut exponent = 0_i32;
    while exponent < 30 && value >= 2.0_f64.powi(exponent - 14) {
        exponent += 1;
    }
    // Units of the last place: 2^-24 for subnormals and the first binade.
    let unit = 2.0_f64.powi(exponent.max(1) - 25);
    let steps = (value / unit).round_ties_even() as u32;
    let base = exponent.max(1) as u32 - 1;
    (base * 1024 + steps) as u16
}
