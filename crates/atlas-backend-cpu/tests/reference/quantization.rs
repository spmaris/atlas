use atlas_testkit::backend::block_scaled_fp8 as fp8_support;
use atlas_testkit::backend::quantization as support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;

fn cpu() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::new()
}

fn geometry_failure<T: std::fmt::Debug>(
    result: Result<T, BackendError>,
    primitive: NumericalPrimitive,
    reason: NumericalGeometryFailure,
) {
    match result {
        Err(BackendError::NumericalGeometry {
            primitive: actual,
            reason: actual_reason,
        }) => {
            assert_eq!(actual, primitive);
            assert_eq!(actual_reason, reason);
        }
        other => panic!("expected {reason:?} for {primitive:?}, received {other:?}"),
    }
}

#[test]
fn bf16_rounding_literals_cover_ties_neighbours_subnormals_and_specials() {
    let literals: [(u32, u32); 20] = [
        (0x3F80_0000, 0x3F80_0000),
        // tie with an even low bit rounds down, with an odd low bit rounds up
        (0x3F80_8000, 0x3F80_0000),
        (0x3F81_8000, 0x3F82_0000),
        (0x3F80_7FFF, 0x3F80_0000),
        (0x3F80_8001, 0x3F81_0000),
        // subnormals: 1 ulp rounds to zero, the tie 0x8000 rounds to even (zero),
        // 0x18000 is a tie with an odd low bit and rounds up to 0x20000
        (0x0000_0001, 0x0000_0000),
        (0x0000_8000, 0x0000_0000),
        (0x0001_8000, 0x0002_0000),
        (0x7F7F_FFFF, 0x7F80_0000),
        (0xFF7F_FFFF, 0xFF80_0000),
        (0x7F80_0000, 0x7F80_0000),
        (0xFF80_0000, 0xFF80_0000),
        (0x8000_0000, 0x8000_0000),
        (0x0000_0000, 0x0000_0000),
        // NaNs stay quiet NaNs, payload high bits kept
        (0x7FC0_0000, 0x7FC0_0000),
        (0x7F80_0001, 0x7FC0_0000),
        (0xFFC0_1234, 0xFFC0_0000),
        (0xBF80_8000, 0xBF80_0000),
        (0xBF81_8000, 0xBF82_0000),
        (0x7F7F_0000, 0x7F7F_0000),
    ];
    let input: Vec<f32> = literals.iter().map(|(i, _)| f32::from_bits(*i)).collect();
    let rounded = run_round(&mut cpu(), &input);
    for ((input, expected), actual) in literals.iter().zip(&rounded) {
        assert_eq!(
            actual.to_bits(),
            *expected,
            "{input:#x} -> {:#x}, expected {expected:#x}",
            actual.to_bits()
        );
    }
}

#[test]
fn bf16_rounding_matches_the_arithmetic_oracle_on_every_probe() {
    let input = bf16_probe_values();
    let expected: Vec<f32> = input.iter().map(|v| oracle_bf16(*v)).collect();
    let actual = run_round(&mut cpu(), &input);
    same_bits(&actual, &expected, "bf16");
    for value in &actual {
        assert_eq!(value.to_bits() & 0xFFFF, 0, "result is a BF16 value");
    }
}

fn quantised_scales(output: &[f32], elements: usize) -> Vec<u32> {
    output[elements..].iter().map(|s| s.to_bits()).collect()
}

#[test]
fn activation_quantization_scale_literals() {
    // amax floor: an all-zero block uses max(0, 1e-4) -> 2^-22 and quantizes to zero.
    let zeros = run_act_quant(&mut cpu(), &[0.0; 128], 128);
    assert_eq!(quantised_scales(&zeros, 128), [0x3480_0000]);
    assert!(zeros[..128].iter().all(|v| v.to_bits() == 0));
    let tiny = run_act_quant(&mut cpu(), &[1e-9; 128], 128);
    assert_eq!(quantised_scales(&tiny, 128), [0x3480_0000]);
    // amax 1.0: 1/448 lies in (2^-9, 2^-8] -> 2^-8; 1.0 / 2^-8 = 256 is an E4M3 value.
    let mut one = vec![0.0; 128];
    one[0] = 1.0;
    let out = run_act_quant(&mut cpu(), &one, 128);
    assert_eq!(quantised_scales(&out, 128), [0x3B80_0000]);
    assert_eq!(out[0], 256.0);
    // amax 448 -> scale exactly 1; amax 449 just above -> scale 2.
    let mut edge = vec![0.0; 128];
    edge[0] = 448.0;
    assert_eq!(
        quantised_scales(&run_act_quant(&mut cpu(), &edge, 128), 128),
        [1.0_f32.to_bits()]
    );
    edge[0] = 449.0;
    assert_eq!(
        quantised_scales(&run_act_quant(&mut cpu(), &edge, 128), 128),
        [2.0_f32.to_bits()]
    );
    // amax 3.0: scale 2^-7, 3 / 2^-7 = 384 is an E4M3 value; the negative sign survives.
    let mut three = vec![0.0; 128];
    three[0] = -3.0;
    let out = run_act_quant(&mut cpu(), &three, 128);
    assert_eq!(quantised_scales(&out, 128), [0x3C00_0000]);
    assert_eq!(out[0], -384.0);
    let mut two_blocks = vec![0.5; 256];
    two_blocks[128] = 4.0;
    let out = run_act_quant(&mut cpu(), &two_blocks, 128);
    let expected_scales: Vec<f32> = [0.5_f32, 4.0]
        .iter()
        .map(|amax| oracle_scale(&[*amax]))
        .collect();
    assert_eq!(&out[256..], &expected_scales[..]);
    let out = run_act_quant(&mut cpu(), &[1.0; 256], 64);
    assert_eq!(out.len(), 256 + 4);
}

#[test]
fn activation_quantization_nan_infinity_and_saturation() {
    // A NaN is ignored by the maximum: the scale comes from the finite values and the
    // NaN element quantizes to NaN.
    let mut block = vec![1.0; 128];
    block[3] = f32::NAN;
    let out = run_act_quant(&mut cpu(), &block, 128);
    assert_eq!(out[128].to_bits(), 0x3B80_0000);
    assert!(out[3].is_nan());
    assert_eq!(out[2], 256.0);
    let out = run_act_quant(&mut cpu(), &[f32::NAN; 128], 128);
    assert_eq!(out[128].to_bits(), 0x3480_0000);
    assert!(out[..128].iter().all(|v| v.is_nan()));
    // An infinity makes the scale infinite: inf / inf is NaN and finite / inf is 0.
    let mut block = vec![1.0; 128];
    block[0] = f32::INFINITY;
    let out = run_act_quant(&mut cpu(), &block, 128);
    assert_eq!(out[128], f32::INFINITY);
    assert!(out[0].is_nan());
    assert_eq!(out[1].to_bits(), 0);
    // The smallest f32 above 448 saturates instead of becoming the NaN code.
    let mut block = vec![0.0; 128];
    block[0] = f32::from_bits(448.0_f32.to_bits() + 1);
    let out = run_act_quant(&mut cpu(), &block, 128);
    assert!(out[0].is_finite());
    same_bits(&out, &oracle_act_quant(&block, 128), "saturation");
}

#[test]
fn e4m3_encoding_matches_the_table_oracle_on_every_boundary_tie_and_neighbour() {
    let probes = encode_probe_values();
    for chunk in probes.chunks(127) {
        let block = unit_scale_block(chunk);
        let actual = run_act_quant(&mut cpu(), &block, 128);
        assert_eq!(actual[128], 1.0, "the pinned block scale is exactly 1");
        let expected = oracle_act_quant(&block, 128);
        same_bits(&actual, &expected, "unit-scale encode");
    }
}

#[test]
fn e4m3_ties_round_to_the_even_code_and_keep_the_sign_of_zero() {
    let cases: [(f32, u32); 8] = [
        // 1.0 (0x38) and 1.125 (0x39): the tie 1.0625 goes to the even code 0x38.
        (1.0625, 1.0_f32.to_bits()),
        // 1.125 (0x39) and 1.25 (0x3A): the tie 1.1875 goes to the even code 0x3A.
        (1.1875, 1.25_f32.to_bits()),
        // smallest subnormal 2^-9 (code 1); the tie 2^-10 to zero (even code 0).
        (0.0009765625, 0x0000_0000),
        (-0.0009765625, 0x8000_0000),
        // 1.5 * 2^-9 is the tie of codes 1 and 2: even is 2 -> 2^-8.
        (0.0029296875, 0.00390625_f32.to_bits()),
        // 448 stays; values in the top gap round to 448 or 416 (never the NaN code).
        (448.0, 448.0_f32.to_bits()),
        (440.0, 448.0_f32.to_bits()),
        (431.0, 416.0_f32.to_bits()),
    ];
    let probe: Vec<f32> = cases.iter().map(|(v, _)| *v).collect();
    let out = run_act_quant(&mut cpu(), &unit_scale_block(&probe), 128);
    for (index, (value, expected)) in cases.iter().enumerate() {
        assert_eq!(
            out[1 + index].to_bits(),
            *expected,
            "{value} -> {:#x}",
            out[1 + index].to_bits()
        );
    }
}

#[test]
fn activation_quantization_matches_the_oracle_across_exponent_ranges_and_block_widths() {
    for (seed, amplitude) in [
        (1_u64, 1e-6_f32),
        (2, 1e-3),
        (3, 0.5),
        (4, 3.0),
        (5, 700.0),
        (6, 3e5),
    ] {
        for block in [32_u64, 64, 128] {
            let x = values(seed * 31 + block, 512, amplitude);
            let actual = run_act_quant(&mut cpu(), &x, block);
            let expected = oracle_act_quant(&x, block as usize);
            same_bits(&actual, &expected, &format!("seed {seed} block {block}"));
        }
    }
}

#[test]
fn activation_quantization_geometry_rejects_zero_non_dividing_and_overflowing_shapes() {
    let primitive = NumericalPrimitive::ActivationQuantization;
    geometry_failure(
        ActivationQuantizationGeometry::new(0, 128),
        primitive,
        NumericalGeometryFailure::ZeroDimension,
    );
    geometry_failure(
        ActivationQuantizationGeometry::new(128, 0),
        primitive,
        NumericalGeometryFailure::ZeroDimension,
    );
    geometry_failure(
        ActivationQuantizationGeometry::new(130, 128),
        primitive,
        NumericalGeometryFailure::Block,
    );
    geometry_failure(
        ActivationQuantizationGeometry::new(u64::MAX / 2, 1),
        primitive,
        NumericalGeometryFailure::Overflow,
    );
    let g = ok(ActivationQuantizationGeometry::new(256, 128));
    assert_eq!((g.elements(), g.block(), g.blocks()), (256, 128, 2));
    assert_eq!(g.input_bytes(), 1024);
    assert_eq!(g.values_bytes(), 1024);
    assert_eq!(g.scales_bytes(), 8);
    assert_eq!(g.output_bytes(), 1032);
}

#[test]
fn kv_fake_quantization_literals_and_oracle() {
    // 1.0 quantizes to 256 * 2^-8: exactly 1.0 again; 0 stays 0; -0.0 keeps its sign.
    let mut block = vec![0.0_f32; 64];
    block[0] = 1.0;
    block[1] = -1.0;
    block[2] = -0.0;
    let out = run_fake_quant(&mut cpu(), &block, 64);
    assert_eq!(out[0], 1.0);
    assert_eq!(out[1], -1.0);
    assert_eq!(out[2].to_bits(), 0x8000_0000);
    assert_eq!(out[3].to_bits(), 0);
    let mut block = vec![0.3_f32; 64];
    block[0] = 1.0;
    let out = run_fake_quant(&mut cpu(), &block, 64);
    assert_ne!(out[1], 0.3);
    assert_eq!(out[1].to_bits() & 0xFFFF, 0);
    for (seed, amplitude) in [(11_u64, 1e-3_f32), (12, 1.0), (13, 40.0), (14, 5e4)] {
        let x = values(seed, 448, amplitude);
        let actual = run_fake_quant(&mut cpu(), &x, 64);
        same_bits(&actual, &oracle_fake_quant(&x, 64), &format!("seed {seed}"));
    }
    let mut x = values(15, 128, 2.0);
    x[5] = f32::NAN;
    x[70] = f32::INFINITY;
    same_bits(
        &run_fake_quant(&mut cpu(), &x, 64),
        &oracle_fake_quant(&x, 64),
        "non-finite",
    );
    geometry_failure(
        KvFakeQuantizationGeometry::new(100, 64),
        NumericalPrimitive::KvFakeQuantization,
        NumericalGeometryFailure::Block,
    );
}

#[test]
fn kv_fake_quantization_acts_in_place_on_a_sub_span_only() {
    let mut b = cpu();
    let x = values(21, 512, 3.0);
    let mut allocation = upload(&mut b, &bytes(&x));
    let g = ok(KvFakeQuantizationGeometry::new(448, 64));
    ok(b.execute_kv_fake_quantization(
        ok(DeviceAllocationViewMut::new(&mut allocation, 0, 448 * 4)),
        g,
    ));
    ok(b.wait());
    let out = read(&mut b, &allocation);
    same_bits(&out[..448], &oracle_fake_quant(&x[..448], 64), "nope");
    same_bits(&out[448..], &x[448..], "rope tail untouched");
}

#[test]
fn fp8_activation_scale_is_multiplied_into_the_weight_scale_before_the_partial() {
    // partial = 2^100 (x = 2^100, w = 1.0 code 0x38), scale_a = 2^100, scale_b = 2^-100:
    // partial * (scale_a * scale_b) = 2^100 stays finite; (partial * scale_a) * scale_b
    // would overflow.
    let two_100 = 2.0_f32.powi(100);
    let out = run_fp8(
        &mut cpu(),
        &[two_100],
        Some(&[two_100]),
        &[0x38],
        &[127 - 100],
        1,
        1,
    );
    assert_eq!(out[0], two_100);
}

#[test]
fn fp8_activation_scales_apply_per_128_column_block() {
    let out = run_fp8(
        &mut cpu(),
        &[1.0; 256],
        Some(&[1.0, 2.0]),
        &[0x38; 256],
        &[127, 127],
        256,
        1,
    );
    assert_eq!(out[0], 384.0);
}

#[test]
fn fp8_with_unit_activation_scales_is_bit_identical_to_the_unscaled_product() {
    for fixture in fp8_support::all_fixtures() {
        let blocks = fixture.in_features.div_ceil(128) as usize;
        let plain = run_fp8(
            &mut cpu(),
            &fixture.x,
            None,
            &fixture.codes,
            &fixture.scales,
            fixture.in_features,
            fixture.out_features,
        );
        let scaled = run_fp8(
            &mut cpu(),
            &fixture.x,
            Some(&vec![1.0; blocks]),
            &fixture.codes,
            &fixture.scales,
            fixture.in_features,
            fixture.out_features,
        );
        same_bits(&scaled, &plain, &fixture.name);
    }
}

#[test]
fn fp8_with_activation_scales_matches_the_oracle_on_quantized_inputs() {
    for (seed, cols, rows) in [(31_u64, 256_u64, 130_u64), (32, 384, 129), (33, 128, 7)] {
        let x = values(seed, cols as usize, 5.0);
        let quantised = oracle_act_quant(&x, 128);
        let (decoded, scales) = quantised.split_at(cols as usize);
        let codes: Vec<u8> = (0..cols * rows)
            .map(|i| {
                let code = ((i * 37 + seed) % 255) as u8;
                if code & 0x7f == 0x7f { 0x38 } else { code }
            })
            .collect();
        let weight_scales: Vec<u8> = (0..rows.div_ceil(128) * cols.div_ceil(128))
            .map(|i| 120 + (i % 12) as u8)
            .collect();
        let expected = oracle_fp8_gemm(
            decoded,
            Some(scales),
            &codes,
            &weight_scales,
            cols as usize,
            rows as usize,
        );
        let actual = run_fp8(
            &mut cpu(),
            decoded,
            Some(scales),
            &codes,
            &weight_scales,
            cols,
            rows,
        );
        same_bits(&actual, &expected, &format!("fp8 seed {seed}"));
    }
}

#[test]
fn fp4_activation_scale_is_applied_left_to_right_and_indexed_by_act_block() {
    // Left to right: (partial * scale_a) * scale_b. partial = 2^100 (x = 2^100, nibble 2 = 1.0)
    // is multiplied by 2^100 first and overflows to infinity before scale_b = 2^-100 applies.
    let two_100 = 2.0_f32.powi(100);
    let mut x = vec![0.0; 32];
    x[0] = two_100;
    let mut packed = vec![0_u8; 16];
    packed[0] = 0x02;
    let out = run_f4(
        &mut cpu(),
        &x,
        Some((&[two_100], 32)),
        &packed,
        &[127 - 100],
        32,
        1,
    );
    assert_eq!(out[0], f32::INFINITY);
    // Indexing kc * 32 / block: 256 columns, 8 weight blocks, activation block 128 -> block k
    // uses scale[k / 4]. x = 1, nibble 2 (1.0), unit weight scales: 4 * 32 * 1 + 4 * 32 * 2.
    let out = run_f4(
        &mut cpu(),
        &[1.0; 256],
        Some((&[1.0, 2.0], 128)),
        &[0x22; 128],
        &[127; 8],
        256,
        1,
    );
    assert_eq!(out[0], 384.0);
    // Activation block 64 -> block k uses scale[k / 2].
    let out = run_f4(
        &mut cpu(),
        &[1.0; 256],
        Some((&[1.0, 2.0, 4.0, 8.0], 64)),
        &[0x22; 128],
        &[127; 8],
        256,
        1,
    );
    assert_eq!(out[0], 2.0 * 32.0 * (1.0 + 2.0 + 4.0 + 8.0));
}

#[test]
fn fp4_with_unit_activation_scales_is_bit_identical_to_the_unscaled_product() {
    for (seed, cols, rows) in [
        (41_u64, 34_u64, 3_u64),
        (42, 256, 5),
        (43, 130, 2),
        (44, 4096, 4),
    ] {
        let x = values(seed, cols as usize, 2.0);
        let packed: Vec<u8> = (0..cols / 2 * rows)
            .map(|i| (i * 37 + seed) as u8)
            .collect();
        let scales: Vec<u8> = (0..rows * cols.div_ceil(32))
            .map(|i| 124 + (i % 6) as u8)
            .collect();
        let plain = run_f4(&mut cpu(), &x, None, &packed, &scales, cols, rows);
        if cols % 32 == 0 {
            let unit = vec![1.0; (cols / 32) as usize];
            let scaled = run_f4(
                &mut cpu(),
                &x,
                Some((&unit, 32)),
                &packed,
                &scales,
                cols,
                rows,
            );
            same_bits(&scaled, &plain, &format!("f4 seed {seed}"));
        }
    }
}

#[test]
fn fp4_with_activation_scales_matches_the_oracle_on_quantized_inputs() {
    for (seed, cols, rows) in [(51_u64, 256_u64, 6_u64), (52, 512, 3), (53, 128, 9)] {
        let x = values(seed, cols as usize, 4.0);
        let quantised = oracle_act_quant(&x, 128);
        let (decoded, scales) = quantised.split_at(cols as usize);
        let packed: Vec<u8> = (0..cols / 2 * rows)
            .map(|i| (i * 73 + seed) as u8)
            .collect();
        let weight_scales: Vec<u8> = (0..rows * cols / 32).map(|i| 122 + (i % 9) as u8).collect();
        let expected = oracle_f4_gemm(
            decoded,
            Some((scales, 128)),
            &packed,
            &weight_scales,
            cols as usize,
            rows as usize,
        );
        let actual = run_f4(
            &mut cpu(),
            decoded,
            Some((scales, 128)),
            &packed,
            &weight_scales,
            cols,
            rows,
        );
        same_bits(&actual, &expected, &format!("f4 seed {seed}"));
    }
}

#[test]
fn fp4_activation_block_must_be_a_multiple_of_32_and_divide_the_columns() {
    let g = ok(PackedF4Geometry::new(256, 1));
    assert_eq!(ok(g.activation_scale_bytes(128)), 8);
    assert_eq!(ok(g.activation_scale_bytes(32)), 32);
    for block in [0, 16, 48, 512] {
        assert!(
            matches!(
                g.activation_scale_bytes(block),
                Err(BackendError::PackedF4Geometry)
            ),
            "block {block}"
        );
    }
}

#[test]
fn weightless_rms_bf16_mode_rounds_every_operation_and_matches_the_oracle() {
    for (seed, features, rows, amplitude) in [
        (61_u64, 512_u64, 4_u64, 3.0_f32),
        (62, 128, 2, 0.01),
        (63, 130, 3, 60.0),
    ] {
        let x: Vec<f32> = values(seed, (features * rows) as usize, amplitude)
            .into_iter()
            .map(oracle_bf16)
            .collect();
        let expected = oracle_rms_bf16(&x, features as usize, 1e-6);
        let actual = run_rms(&mut cpu(), &x, rows, features, 1e-6, true);
        same_bits(&actual, &expected, &format!("rms seed {seed}"));
        let plain = run_rms(&mut cpu(), &x, rows, features, 1e-6, false);
        assert_ne!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the BF16 mode changes the result"
        );
        for value in &actual {
            assert_eq!(value.to_bits() & 0xFFFF, 0);
        }
    }
}

#[test]
fn sink_attention_bf16_mode_rounds_probabilities_and_output_and_matches_the_oracle() {
    for (seed, heads, head_dim, keys) in [
        (71_u64, 3_u64, 64_u64, 1_u64),
        (72, 2, 32, 4),
        (73, 4, 130, 3),
    ] {
        let q = values(seed, (heads * head_dim) as usize, 1.5);
        let k = values(seed + 100, (keys * head_dim) as usize, 1.5);
        let s = values(seed + 200, heads as usize, 1.0);
        let expected = oracle_sink_bf16(&q, &k, &s, heads as usize, head_dim as usize);
        let actual = run_sink(&mut cpu(), &q, &k, &s, heads, head_dim, true);
        // The exponential is the one transcendental: CPU is the same libm as the oracle.
        same_bits(&actual, &expected, &format!("sink seed {seed}"));
        for value in &actual {
            assert_eq!(value.to_bits() & 0xFFFF, 0);
        }
    }
    // One key and a sink far below the score: p = 1 exactly and the output is bf16(kv / (1 + tiny)).
    let out = run_sink(&mut cpu(), &[1.0; 4], &[0.5; 4], &[-30.0], 1, 4, true);
    assert!(out.iter().all(|v| (*v - 0.5).abs() < 1e-3));
}

#[test]
fn the_default_modes_of_the_rms_and_the_sink_attention_are_unchanged() {
    let x = values(81, 256, 3.0);
    let a = run_rms(&mut cpu(), &x, 2, 128, 1e-6, false);
    let g = ok(UnweightedRmsGeometry::new(2, 128, 1e-6));
    assert!(!g.bf16_rounding());
    assert!(g.with_bf16_rounding().bf16_rounding());
    let mut expected = vec![];
    for row in x.chunks(128) {
        let mut total = 0.0_f32;
        let mut partial = 0.0_f32;
        for v in row {
            partial += v * v;
        }
        total += partial;
        let scale = 1.0 / (total / 128.0 + 1e-6_f32).sqrt();
        expected.extend(row.iter().map(|v| v * scale));
    }
    same_bits(&a, &expected, "plain rms");
    let sink = ok(SinkAttentionGeometry::new(
        1,
        4,
        1,
        atlas_core::StoredDType::F32,
    ));
    assert!(!sink.bf16_rounding());
    assert!(sink.with_bf16_rounding().bf16_rounding());
}

fn raw(b: &mut ReferenceDeviceMemory, byte_len: usize) -> ReferenceAllocation {
    upload(b, &vec![0xaa; byte_len])
}

#[test]
fn quantization_spans_must_be_exact_aligned_and_on_this_device() {
    let g = ok(ActivationQuantizationGeometry::new(8, 4));
    for case in 0..6 {
        let mut b = cpu();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 4096);
        let input = if case == 4 {
            raw(&mut other, 40)
        } else {
            raw(&mut b, 40)
        };
        let mut output = raw(&mut b, 48);
        let before = ok(b.probe().timeline()).len();
        let (input_span, output_span) = match case {
            0 => ((0, 28), (0, 40)), // short input
            1 => ((0, 32), (0, 36)), // short output
            2 => ((1, 32), (0, 40)), // misaligned input
            3 => ((0, 32), (2, 40)), // misaligned output
            4 => ((0, 32), (0, 40)), // foreign input
            _ => ((0, 36), (0, 40)), // long input
        };
        let result = b.execute_activation_quantization(
            ok(DeviceAllocationView::new(
                &input,
                input_span.0,
                input_span.1,
            )),
            g,
            ok(DeviceAllocationViewMut::new(
                &mut output,
                output_span.0,
                output_span.1,
            )),
        );
        assert!(result.is_err(), "case {case}: {result:?}");
        assert_eq!(ok(b.probe().timeline()).len(), before, "case {case}");
        assert_eq!(
            ok(b.read_allocation_bytes(&output, 0, 48)),
            vec![0xaa; 48],
            "case {case}"
        );
    }
    for (offset, length) in [(0_u64, 12_u64), (0, 20), (2, 16)] {
        let mut b = cpu();
        let mut span = raw(&mut b, 24);
        let before = ok(b.probe().timeline()).len();
        let fake = b.execute_kv_fake_quantization(
            ok(DeviceAllocationViewMut::new(&mut span, offset, length)),
            ok(KvFakeQuantizationGeometry::new(4, 2)),
        );
        let round = b.execute_bf16_rounding(
            ok(DeviceAllocationViewMut::new(&mut span, offset, length)),
            ok(Bf16RoundingGeometry::new(4)),
        );
        assert!(fake.is_err() && round.is_err(), "({offset},{length})");
        assert_eq!(ok(b.probe().timeline()).len(), before);
        assert_eq!(ok(b.read_allocation_bytes(&span, 0, 24)), vec![0xaa; 24]);
    }
}

#[test]
fn activation_scale_spans_must_be_exact_aligned_and_on_this_device() {
    for case in 0..4 {
        let mut b = cpu();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 4096);
        let input = raw(&mut b, 1024);
        let weights = raw(&mut b, 256);
        let weight_scales = raw(&mut b, 2);
        let act = if case == 3 {
            raw(&mut other, 16)
        } else {
            raw(&mut b, 16)
        };
        let mut output = raw(&mut b, 4);
        let before = ok(b.probe().timeline()).len();
        let (offset, length) = match case {
            0 => (0, 4),  // short
            1 => (0, 12), // long
            2 => (2, 8),  // misaligned
            _ => (0, 8),  // foreign
        };
        let result = b.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
            ok(DeviceAllocationView::new(&input, 0, 1024)),
            ok(DeviceAllocationView::new(&act, offset, length)),
            ok(DeviceAllocationView::new(&weights, 0, 256)),
            ok(DeviceAllocationView::new(&weight_scales, 0, 2)),
            ok(BlockScaledFp8Geometry::new(256, 1)),
            ok(DeviceAllocationViewMut::new(&mut output, 0, 4)),
        );
        assert!(result.is_err(), "fp8 case {case}: {result:?}");
        assert_eq!(ok(b.probe().timeline()).len(), before, "fp8 case {case}");
        assert_eq!(ok(b.read_allocation_bytes(&output, 0, 4)), vec![0xaa; 4]);
        let packed = raw(&mut b, 32);
        let f4_scales = raw(&mut b, 2);
        let before = ok(b.probe().timeline()).len();
        let result = b.execute_packed_f4_with_activation_scales_to_f32(
            ok(DeviceAllocationView::new(&input, 0, 256)),
            ok(DeviceAllocationView::new(&act, offset, length)),
            32,
            ok(DeviceAllocationView::new(&packed, 0, 32)),
            ok(DeviceAllocationView::new(&f4_scales, 0, 2)),
            ok(PackedF4Geometry::new(64, 1)),
            ok(DeviceAllocationViewMut::new(&mut output, 0, 4)),
        );
        assert!(result.is_err(), "fp4 case {case}: {result:?}");
        assert_eq!(ok(b.probe().timeline()).len(), before, "fp4 case {case}");
        assert_eq!(ok(b.read_allocation_bytes(&output, 0, 4)), vec![0xaa; 4]);
    }
}

fn fault_probe(primitive: NumericalPrimitive, operation: NumericalExecutionOperation) {
    let plan = match operation {
        NumericalExecutionOperation::Execute => {
            ReferenceFaultPlan::new().fail_numerical_on_call(primitive, 1)
        }
        NumericalExecutionOperation::Synchronize => ReferenceFaultPlan::new().fail_wait_on_call(3),
    };
    let mut b = ReferenceDeviceMemory::with_fault_plan(plan);
    let input = upload(&mut b, &bytes(&[1.0; 8]));
    let mut out = upload(&mut b, &[0xaa; 40]);
    let result = match (primitive, operation) {
        (NumericalPrimitive::ActivationQuantization, NumericalExecutionOperation::Execute) => b
            .execute_activation_quantization(
                view(&input),
                ok(ActivationQuantizationGeometry::new(8, 4)),
                ok(DeviceAllocationViewMut::new(&mut out, 0, 40)),
            ),
        (NumericalPrimitive::ActivationQuantization, _) => b.wait(),
        (NumericalPrimitive::KvFakeQuantization, NumericalExecutionOperation::Execute) => b
            .execute_kv_fake_quantization(
                ok(DeviceAllocationViewMut::new(&mut out, 0, 32)),
                ok(KvFakeQuantizationGeometry::new(8, 4)),
            ),
        (NumericalPrimitive::KvFakeQuantization, _) => b.wait(),
        (NumericalPrimitive::Bf16Rounding, NumericalExecutionOperation::Execute) => b
            .execute_bf16_rounding(
                ok(DeviceAllocationViewMut::new(&mut out, 0, 32)),
                ok(Bf16RoundingGeometry::new(8)),
            ),
        (NumericalPrimitive::Bf16Rounding, _) => b.wait(),
        other => panic!("not a quantization primitive: {other:?}"),
    };
    match operation {
        NumericalExecutionOperation::Execute => assert!(
            matches!(
                result,
                Err(BackendError::ReferenceNumericalFault { primitive: p, operation: o, call: 1 })
                    if p == primitive && o == operation
            ),
            "{primitive:?} {operation:?}: {result:?}"
        ),
        NumericalExecutionOperation::Synchronize => assert!(
            matches!(
                result,
                Err(BackendError::ReferenceMemoryFault {
                    operation: DeviceMemoryOperation::Synchronize,
                    call: 3
                })
            ),
            "{primitive:?} {operation:?}: {result:?}"
        ),
    }
    if operation == NumericalExecutionOperation::Execute {
        assert_eq!(
            ok(b.read_allocation_bytes(&out, 0, 40)),
            vec![0xaa; 40],
            "a failed execute writes nothing"
        );
    }
    let failed = ok(b.probe().timeline())
        .iter()
        .filter(|event| {
            (match operation {
                NumericalExecutionOperation::Execute => matches!(event.operation(), ReferenceOperation::Numerical { primitive: p, operation: o } if p == primitive && o == operation),
                NumericalExecutionOperation::Synchronize => matches!(event.operation(), ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)),
            }) && event.outcome() == DeviceMemoryOutcome::Failed
        })
        .count();
    assert_eq!(failed, 1, "the journal records the failed call");
}

#[test]
fn every_quantization_primitive_honours_the_fault_plan_for_execute_and_synchronize() {
    for primitive in [
        NumericalPrimitive::ActivationQuantization,
        NumericalPrimitive::KvFakeQuantization,
        NumericalPrimitive::Bf16Rounding,
    ] {
        for operation in [
            NumericalExecutionOperation::Execute,
            NumericalExecutionOperation::Synchronize,
        ] {
            fault_probe(primitive, operation);
        }
    }
}

#[test]
fn the_activation_scaled_linears_share_the_existing_primitives_fault_counters() {
    let mut b = ReferenceDeviceMemory::with_fault_plan(
        ReferenceFaultPlan::new()
            .fail_numerical_on_call(NumericalPrimitive::BlockScaledFp8Linear, 1),
    );
    let input = upload(&mut b, &bytes(&[1.0; 128]));
    let act = upload(&mut b, &bytes(&[1.0]));
    let weights = upload(&mut b, &[0x38; 128]);
    let scales = upload(&mut b, &[127]);
    let mut out = upload(&mut b, &[0; 4]);
    let result = b.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
        view(&input),
        view(&act),
        view(&weights),
        view(&scales),
        ok(BlockScaledFp8Geometry::new(128, 1)),
        ok(DeviceAllocationViewMut::new(&mut out, 0, 4)),
    );
    assert!(matches!(
        result,
        Err(BackendError::ReferenceNumericalFault {
            primitive: NumericalPrimitive::BlockScaledFp8Linear,
            call: 1,
            ..
        })
    ));
}

#[test]
fn the_journal_records_completed_quantization_calls_with_allocation_offset_and_length() {
    let mut b = cpu();
    let _ = run_act_quant(&mut b, &[1.0; 8], 4);
    let _ = run_fake_quant(&mut b, &[1.0; 8], 4);
    let _ = run_round(&mut b, &[1.0; 8]);
    let events = ok(b.probe().timeline());
    for (primitive, bytes) in [
        (NumericalPrimitive::ActivationQuantization, 40),
        (NumericalPrimitive::KvFakeQuantization, 32),
        (NumericalPrimitive::Bf16Rounding, 32),
    ] {
        let execute = events.iter().find(|e| {
            matches!(e.operation(), ReferenceOperation::Numerical { primitive: p, operation: NumericalExecutionOperation::Execute } if p == primitive)
        });
        let execute = execute.unwrap_or_else(|| panic!("{primitive:?} execute event"));
        assert_eq!(execute.outcome(), DeviceMemoryOutcome::Completed);
        assert_eq!(execute.byte_len(), bytes);
        assert!(execute.allocation().is_some());
        assert_eq!(execute.offset(), 0);
    }
}
