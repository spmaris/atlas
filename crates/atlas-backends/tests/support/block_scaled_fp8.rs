#![allow(
    dead_code,
    reason = "shared by the reference and ROCm test targets, each using a subset"
)]
use atlas_backends::*;

pub fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}

#[derive(Clone)]
pub struct Fixture {
    pub name: String,
    pub in_features: u64,
    pub out_features: u64,
    pub x: Vec<f32>,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

pub fn e4m3_f64(code: u8) -> f64 {
    if code & 0x7f == 0x7f {
        return f64::NAN;
    }
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f64::from(code & 7);
    sign * if exponent == 0 {
        mantissa / 8.0 * 2f64.powi(-6)
    } else {
        (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
    }
}

pub fn ue8m0_f64(byte: u8) -> f64 {
    if byte == 255 {
        f64::NAN
    } else {
        2f64.powi(i32::from(byte) - 127)
    }
}

/// Fills the 256 codes down the rows with input `[1]`; the first and second
/// 128-row blocks use scales 127 (x1) and 129 (x4).
pub fn all_codes() -> Fixture {
    Fixture {
        name: "all_256_codes".into(),
        in_features: 1,
        out_features: 256,
        x: vec![1.0],
        codes: (0..=255).collect(),
        scales: vec![127, 129],
    }
}

pub fn single(code: u8, x: f32, scale: u8) -> Fixture {
    Fixture {
        name: format!("single_code_{code:02x}_scale_{scale}"),
        in_features: 1,
        out_features: 1,
        x: vec![x],
        codes: vec![code],
        scales: vec![scale],
    }
}

pub fn scale_endpoints() -> Vec<Fixture> {
    let mut fixtures = vec![];
    for scale in [0, 1, 126, 127, 128, 253, 254, 255] {
        for code in [0x01, 0x38, 0x7e, 0xfe] {
            fixtures.push(single(code, 1.0, scale));
        }
    }
    fixtures
}

/// Exactly representable data (multiples of 1/2 in x*w, power-of-two scales),
/// so every f32 summation order gives the identical, f64-checkable result.
pub fn partial_blocks(out_features: u64, in_features: u64) -> Fixture {
    let palette = [0x00, 0x30, 0x38, 0x3c, 0x40, 0xb0, 0xb8, 0xbc, 0xc0];
    let mut state = 0x2545_f491_u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 16) as usize
    };
    let n = (out_features * in_features) as usize;
    let scale_count = (out_features.div_ceil(128) * in_features.div_ceil(128)) as usize;
    Fixture {
        name: format!("partial_blocks_{out_features}x{in_features}"),
        in_features,
        out_features,
        x: (0..in_features)
            .map(|_| (next() % 7) as f32 - 3.0)
            .collect(),
        codes: (0..n).map(|_| palette[next() % palette.len()]).collect(),
        scales: (0..scale_count).map(|_| 125 + (next() % 6) as u8).collect(),
    }
}

/// `1.0` in block 0 and 128 inputs of 2^-24 in block 1. Per-block-then-scale
/// gives `1 + 2^-17`; a flat sequential sum rounds every 2^-24 away.
pub fn block_partial_then_scale() -> Fixture {
    let mut x = vec![0.0; 256];
    x[0] = 1.0;
    for value in &mut x[128..] {
        *value = 2f32.powi(-24);
    }
    Fixture {
        name: "block_partial_then_scale".into(),
        in_features: 256,
        out_features: 1,
        x,
        codes: vec![0x38; 256],
        scales: vec![127, 127],
    }
}

/// Block 1 is scaled x2 after its partial sum is formed: `1 + 2^-16`.
pub fn scale_applied_to_partial() -> Fixture {
    let mut fixture = block_partial_then_scale();
    fixture.name = "scale_applied_to_partial".into();
    fixture.scales = vec![127, 128];
    fixture
}

/// `1.0` then 127 inputs of 2^-24 in one block: ascending order stays `1.0`
/// (each add ties to even), a descending order would exceed it.
pub fn ascending_order_within_block() -> Fixture {
    let mut x = vec![2f32.powi(-24); 128];
    x[0] = 1.0;
    Fixture {
        name: "ascending_order_within_block".into(),
        in_features: 128,
        out_features: 1,
        x,
        codes: vec![0x38; 128],
        scales: vec![127],
    }
}

/// Rows 1 and 2 hold NaN codes (0x7f on a live input, 0xff on a zero input);
/// the second 128-row block has scale 255 (NaN). Row 0 stays clean
/// (`out` = 129, `in` = 2).
pub fn nan_rows() -> Fixture {
    let mut codes = vec![0x38; 129 * 2];
    codes[2] = 0x7f;
    codes[5] = 0xff;
    Fixture {
        name: "nan_rows".into(),
        in_features: 2,
        out_features: 129,
        x: vec![1.0, 0.0],
        codes,
        scales: vec![127, 255],
    }
}

pub fn all_fixtures() -> Vec<Fixture> {
    let mut fixtures = vec![
        all_codes(),
        partial_blocks(130, 200),
        partial_blocks(257, 129),
        partial_blocks(1, 1),
        partial_blocks(128, 128),
        block_partial_then_scale(),
        scale_applied_to_partial(),
        ascending_order_within_block(),
        nan_rows(),
    ];
    fixtures.extend(scale_endpoints());
    fixtures
}

pub fn evaluate<B: BlockScaledFp8LinearBackend + BoundedF32ReadbackBackend>(
    backend: &mut B,
    fixture: &Fixture,
) -> Vec<f32> {
    let geometry = ok(BlockScaledFp8Geometry::new(
        fixture.in_features,
        fixture.out_features,
    ));
    let x: Vec<u8> = fixture.x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut input = ok(backend.allocate_device_bytes(geometry.input_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut input, 0, &x));
    let mut weights = ok(backend.allocate_device_bytes(geometry.weight_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut weights, 0, &fixture.codes));
    let mut scales = ok(backend.allocate_device_bytes(geometry.scale_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut scales, 0, &fixture.scales));
    let mut output = ok(backend.allocate_device_bytes(geometry.output_bytes()));
    ok(backend.synchronize_device_transfers());
    ok(backend.execute_block_scaled_fp8_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, geometry.input_bytes())),
        ok(DeviceAllocationView::new(
            &weights,
            0,
            geometry.weight_bytes(),
        )),
        ok(DeviceAllocationView::new(
            &scales,
            0,
            geometry.scale_bytes(),
        )),
        geometry,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            geometry.output_bytes(),
        )),
    ));
    ok(backend.synchronize_block_scaled_fp8_linear());
    let mut values = vec![0.0; fixture.out_features as usize];
    ok(backend.read_f32_slice(
        ok(DeviceAllocationView::new(
            &output,
            0,
            geometry.output_bytes(),
        )),
        &mut values,
    ));
    ok(backend.synchronize_f32_readback());
    for allocation in [&mut input, &mut weights, &mut scales, &mut output] {
        ok(backend.release_device_allocation(allocation));
    }
    values
}
