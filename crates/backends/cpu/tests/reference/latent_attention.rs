use atlas_testkit::backend::latent_attention as support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;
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
fn rms_literal_row_scales_by_the_reciprocal_square_root() {
    let out = run_rms(&mut cpu(), &[2., 2., 2., 2.], 1, 4, 5.0);
    let scale = 1.0_f32 / 3.0;
    same_bits(&out, &[2. * scale; 4], "literal");
}

#[test]
fn rms_rows_are_independent_and_unweighted() {
    let x = [1., 2., 3., 4., -8., 0., 0., 0.];
    let out = run_rms(&mut cpu(), &x, 2, 4, 1e-6);
    let row0 = 1.0_f32 / ((1. + 4. + 9. + 16.) / 4.0_f32 + 1e-6).sqrt();
    let row1 = 1.0_f32 / (64.0_f32 / 4.0 + 1e-6).sqrt();
    same_bits(
        &out,
        &[
            1. * row0,
            2. * row0,
            3. * row0,
            4. * row0,
            -8. * row1,
            0.,
            0.,
            0.,
        ],
        "rows",
    );
    let mut other = x;
    other[4] = 100.;
    let again = run_rms(&mut cpu(), &other, 2, 4, 1e-6);
    same_bits(&out[..4], &again[..4], "row 0 unaffected");
}

#[test]
fn rms_follows_the_block_order_not_a_sequential_sum() {
    let features = 256;
    let mut x = vec![1.0_f32; features];
    x[0] = 1e4;
    let blocked = oracle_rms(&x, features, 1e-6);
    let sequential = oracle_rms_sequential(&x, features, 1e-6);
    assert_ne!(
        blocked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        sequential.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the fixture must discriminate the two summation orders"
    );
    let out = run_rms(&mut cpu(), &x, 1, features as u64, 1e-6);
    same_bits(&out, &blocked, "blocked");
}

#[test]
fn rms_matches_the_independent_oracle_bit_for_bit() {
    for (rows, features) in [(1, 1), (1, 7), (3, 128), (2, 129), (4, 300), (64, 512)] {
        let x = values((rows * 1000 + features) as u64, rows * features, 3.0);
        let out = run_rms(&mut cpu(), &x, rows as u64, features as u64, 1e-6);
        same_bits(&out, &oracle_rms(&x, features, 1e-6), "oracle");
    }
}

#[test]
fn rms_propagates_non_finite_values_per_row() {
    let nan = run_rms(
        &mut cpu(),
        &[f32::NAN, 1., 1., 1., 2., 2., 2., 2.],
        2,
        4,
        1e-6,
    );
    assert!(nan[..4].iter().all(|v| v.is_nan()), "NaN poisons its row");
    assert!(
        nan[4..].iter().all(|v| v.is_finite()),
        "other rows are intact"
    );
    // An infinity makes mean = inf, scale = 0, so inf * 0 = NaN and 1 * 0 = 0.
    let inf = run_rms(&mut cpu(), &[f32::INFINITY, 1.], 1, 2, 1e-6);
    assert!(inf[0].is_nan());
    assert_eq!(inf[1].to_bits(), 0.0_f32.to_bits());
}

#[test]
fn rms_geometry_rejects_zero_overflow_and_bad_epsilon() {
    let p = NumericalPrimitive::UnweightedRmsNormalization;
    geometry_failure(
        UnweightedRmsGeometry::new(0, 4, 1e-6),
        p,
        NumericalGeometryFailure::ZeroDimension,
    );
    geometry_failure(
        UnweightedRmsGeometry::new(1, 0, 1e-6),
        p,
        NumericalGeometryFailure::ZeroDimension,
    );
    geometry_failure(
        UnweightedRmsGeometry::new(u64::MAX, 2, 1e-6),
        p,
        NumericalGeometryFailure::Overflow,
    );
    geometry_failure(
        UnweightedRmsGeometry::new(1 << 62, 1, 1e-6),
        p,
        NumericalGeometryFailure::Overflow,
    );
    for epsilon in [0., -1e-6, f32::NAN, f32::INFINITY] {
        geometry_failure(
            UnweightedRmsGeometry::new(1, 4, epsilon),
            p,
            NumericalGeometryFailure::Epsilon,
        );
    }
    let g = ok(UnweightedRmsGeometry::new(3, 5, 1e-6));
    assert_eq!((g.rows(), g.features(), g.bytes()), (3, 5, 60));
    assert_eq!(g.epsilon(), 1e-6);
}

#[test]
fn rotary_position_zero_applies_the_rotation_and_its_signed_zeros() {
    // Pairs are (a, b); cos = +1 and sin = +0 forward, -0 inverse. Hand-derived
    // from IEEE: x - y = x + (-y), and a product's sign is the xor of its
    // operands' signs.
    let zero = 0.0_f32;
    let neg = -0.0_f32;
    let cases: [([f32; 2], [f32; 2], [f32; 2]); 4] = [
        ([zero, zero], [zero, zero], [zero, zero]),
        ([zero, neg], [zero, zero], [zero, neg]),
        ([neg, zero], [neg, zero], [zero, zero]),
        ([neg, neg], [zero, neg], [neg, zero]),
    ];
    for (input, forward, inverse) in cases {
        let x = [7.5, -3.25, input[0], input[1]];
        let f = run_rotary(&mut cpu(), &x, 1, 4, 2, 10000., None, 0, false);
        same_bits(&f, &[7.5, -3.25, forward[0], forward[1]], "forward");
        let i = run_rotary(&mut cpu(), &x, 1, 4, 2, 10000., None, 0, true);
        same_bits(&i, &[7.5, -3.25, inverse[0], inverse[1]], "inverse");
    }
}

#[test]
fn rotary_position_zero_leaves_finite_nonzero_values_unchanged() {
    let x = values(5, 3 * 10, 4.0);
    let out = run_rotary(&mut cpu(), &x, 3, 10, 6, 160_000., None, 0, false);
    same_bits(&out, &x, "forward");
    let out = run_rotary(&mut cpu(), &x, 3, 10, 6, 160_000., None, 0, true);
    same_bits(&out, &x, "inverse");
}

#[test]
fn rotary_copies_the_leading_features_and_rotates_only_the_tail() {
    let x = values(9, 2 * 8, 2.0);
    let out = run_rotary(&mut cpu(), &x, 2, 8, 4, 100., None, 3, false);
    for row in 0..2 {
        same_bits(&out[row * 8..row * 8 + 4], &x[row * 8..row * 8 + 4], "nope");
        assert_ne!(out[row * 8 + 4].to_bits(), x[row * 8 + 4].to_bits());
    }
    let freqs = oracle_frequencies(4, 100., None);
    same_bits(
        &out,
        &oracle_tail_rotary(&x, 8, 4, &freqs, 3, false),
        "oracle",
    );
}

#[test]
fn rotary_frequencies_pin_the_plain_formula() {
    let g = ok(TailRotaryGeometry::new(1, 4, 4, 100., None, 0, false));
    same_bits(g.frequencies(), &[1.0, 1.0 / 10.0], "plain frequencies");
}

fn f64_frequencies(dims: usize, base: f64, yarn: Option<(f64, usize, f64, f64)>) -> Vec<f64> {
    let mut freqs: Vec<f64> = (0..dims / 2)
        .map(|i| base.powf(-((2 * i) as f64) / dims as f64))
        .collect();
    if let Some((factor, original, fast, slow)) = yarn {
        let correction = |rotations: f64| {
            dims as f64 * (original as f64 / (rotations * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = correction(fast).floor().max(0.0);
        let high = correction(slow).ceil().min((dims - 1) as f64);
        let max = if low == high { high + 0.001 } else { high };
        for (i, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f64 - low) / (max - low)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *freq = *freq / factor * (1.0 - smooth) + *freq * smooth;
        }
    }
    freqs
}

#[test]
fn yarn_frequencies_match_the_f64_formula_and_interpolate_low_frequencies() {
    let yarn = ok(YarnParameters::new(16., 65_536, 32., 1.));
    let plain = ok(TailRotaryGeometry::new(1, 64, 64, 160_000., None, 0, false));
    let blended = ok(TailRotaryGeometry::new(
        1,
        64,
        64,
        160_000.,
        Some(yarn),
        0,
        false,
    ));
    let reference = f64_frequencies(64, 160_000., Some((16., 65_536, 32., 1.)));
    assert_eq!(blended.frequencies().len(), 32);
    for (i, (got, want)) in blended.frequencies().iter().zip(&reference).enumerate() {
        assert!(
            (f64::from(*got) - want).abs() <= 2e-6 * want.abs(),
            "frequency {i}: {got} vs {want}"
        );
    }
    assert_eq!(
        blended.frequencies()[0].to_bits(),
        plain.frequencies()[0].to_bits()
    );
    let last = plain.frequencies().len() - 1;
    let ratio = plain.frequencies()[last] / blended.frequencies()[last];
    assert!((ratio - 16.0).abs() < 1e-4, "ratio {ratio}");
    same_bits(
        blended.frequencies(),
        &oracle_frequencies(64, 160_000., Some((16., 65_536, 32., 1.))),
        "f32 oracle",
    );
}

#[test]
fn rotary_at_later_positions_matches_the_f64_formula_within_the_stated_tolerance() {
    // |error| <= (|a| + |b|) * 1.5e-7 * (theta + 2): the f32 angle carries a
    // relative rounding error of about 2^-23, which sin/cos amplify by theta.
    let dims = 8;
    let freqs = f64_frequencies(dims, 10_000., None);
    for position in [1_u64, 7, 100, 4096] {
        for inverse in [false, true] {
            let x = values(position, 2 * 12, 2.0);
            let out = run_rotary(
                &mut cpu(),
                &x,
                2,
                12,
                dims as u64,
                10_000.,
                None,
                position,
                inverse,
            );
            for row in 0..2 {
                for (pair, freq) in freqs.iter().enumerate() {
                    let theta = position as f64 * freq;
                    let (sin, cos) = theta.sin_cos();
                    let sin = if inverse { -sin } else { sin };
                    let base = row * 12 + 4 + 2 * pair;
                    let (a, b) = (f64::from(x[base]), f64::from(x[base + 1]));
                    let expected = [a * cos - b * sin, a * sin + b * cos];
                    let tolerance = (a.abs() + b.abs()) * 1.5e-7 * (theta + 2.0);
                    for k in 0..2 {
                        let got = f64::from(out[base + k]);
                        assert!(
                            (got - expected[k]).abs() <= tolerance,
                            "pos {position} inv {inverse} pair {pair}: {got} vs {}",
                            expected[k]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn inverse_rotary_undoes_the_forward_rotation() {
    let x = values(21, 4 * 16, 3.0);
    let yarn = ok(YarnParameters::new(4., 512, 32., 1.));
    for position in [1_u64, 5, 33] {
        let forward = run_rotary(
            &mut cpu(),
            &x,
            4,
            16,
            8,
            160_000.,
            Some(yarn),
            position,
            false,
        );
        let back = run_rotary(
            &mut cpu(),
            &forward,
            4,
            16,
            8,
            160_000.,
            Some(yarn),
            position,
            true,
        );
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() <= 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
        }
    }
}

#[test]
fn rotary_matches_the_independent_oracle_bit_for_bit() {
    for (rows, width, dims, position, inverse) in [
        (1, 4, 4, 0, false),
        (8, 16, 6, 0, true),
        (2, 70, 64, 5, false),
        (3, 70, 64, 1000, true),
        (64, 512, 64, 0, false),
    ] {
        let x = values((rows * 31 + width) as u64, rows * width, 2.0);
        let yarn = ok(YarnParameters::new(16., 65_536, 32., 1.));
        let out = run_rotary(
            &mut cpu(),
            &x,
            rows as u64,
            width as u64,
            dims as u64,
            160_000.,
            Some(yarn),
            position,
            inverse,
        );
        let freqs = oracle_frequencies(dims, 160_000., Some((16., 65_536, 32., 1.)));
        same_bits(
            &out,
            &oracle_tail_rotary(&x, width, dims, &freqs, position, inverse),
            "oracle",
        );
    }
}

#[test]
fn rotary_propagates_non_finite_values_within_a_pair_only() {
    let x = [1., 1., f32::NAN, 2., 3., 4., 5., 6.];
    let out = run_rotary(&mut cpu(), &x, 1, 8, 6, 100., None, 2, false);
    assert_eq!(&out[..2], &x[..2], "leading features are copied");
    assert!(out[2].is_nan() && out[3].is_nan(), "a NaN poisons its pair");
    assert!(out[4].is_finite() && out[5].is_finite());
    assert!(out[6].is_finite() && out[7].is_finite());
    let y = [f32::NAN, 1., 1., 1., 1., 1.];
    let out = run_rotary(&mut cpu(), &y, 1, 6, 4, 100., None, 1, false);
    assert!(out[0].is_nan());
}

#[test]
fn rotary_geometry_rejects_every_invalid_field() {
    let p = NumericalPrimitive::TailRotary;
    use NumericalGeometryFailure::*;
    let new = |rows, width, dims, base, position| {
        TailRotaryGeometry::new(rows, width, dims, base, None, position, false)
    };
    geometry_failure(new(0, 8, 4, 100., 0), p, ZeroDimension);
    geometry_failure(new(1, 0, 4, 100., 0), p, ZeroDimension);
    geometry_failure(new(u64::MAX, 8, 4, 100., 0), p, Overflow);
    geometry_failure(new(1 << 62, 1, 1, 100., 0), p, Overflow);
    for dims in [0, 3, 10, 9] {
        geometry_failure(new(1, 8, dims, 100., 0), p, RotaryDimensions);
    }
    geometry_failure(new(1, 600, 514, 100., 0), p, RotaryDimensions);
    assert!(new(1, 600, 512, 100., 0).is_ok());
    for base in [1., 0.5, f64::NAN, f64::INFINITY, -2.] {
        geometry_failure(new(1, 8, 4, base, 0), p, RotaryBase);
    }
    geometry_failure(new(1, 8, 4, 100., 16_777_217), p, Position);
    assert!(new(1, 8, 4, 100., 16_777_216).is_ok());
    for (factor, length, fast, slow) in [
        (0., 100, 32., 1.),
        (f64::NAN, 100, 32., 1.),
        (16., 0, 32., 1.),
        (16., 100, 0., 1.),
        (16., 100, 32., f64::INFINITY),
    ] {
        geometry_failure(
            YarnParameters::new(factor, length, fast, slow),
            p,
            RotaryYarn,
        );
    }
    let g = ok(new(2, 8, 4, 100., 3));
    assert_eq!(
        (
            g.rows(),
            g.width(),
            g.rotary_dimensions(),
            g.position(),
            g.inverse()
        ),
        (2, 8, 4, 3, false)
    );
    assert_eq!(g.bytes(), 64);
}

#[test]
fn sink_attention_with_one_key_halves_the_value_when_the_sink_equals_the_score() {
    let score = 11.0_f32 * ((2.0_f64).powf(-0.5) as f32);
    let out = run_sink(
        &mut cpu(),
        &[1., 2.],
        &[3., 4.],
        &[score],
        1,
        2,
        StoredDType::F32,
    );
    same_bits(&out, &[1.5, 2.0], "k=1");
}

#[test]
fn a_dominant_sink_drives_the_output_to_zero_and_a_negligible_sink_changes_nothing() {
    let key = [3., -4.];
    // exp(100) overflows f32, the denominator is +inf and 3/inf = +0, -4/inf = -0.
    let out = run_sink(&mut cpu(), &[0., 0.], &key, &[100.], 1, 2, StoredDType::F32);
    same_bits(&out, &[0.0, -0.0], "dominant sink (overflow)");
    let out = run_sink(&mut cpu(), &[0., 0.], &key, &[50.], 1, 2, StoredDType::F32);
    assert!(
        out[0] > 0. && out[0] < 1e-20 && out[1] < 0. && out[1] > -1e-20,
        "{out:?}"
    );
    // exp(-100) is a denormal that vanishes next to 1: the value passes through.
    let out = run_sink(
        &mut cpu(),
        &[0., 0.],
        &key,
        &[-100.],
        1,
        2,
        StoredDType::F32,
    );
    same_bits(&out, &key, "negligible sink");
}

#[test]
fn sink_attention_with_several_keys_matches_literal_values() {
    let q = [2., 0., 0., 0.];
    let keys = [2., 0., 0., 0., 0., 0., 0., 0., -2., 0., 0., 0.];
    let out = run_sink(&mut cpu(), &q, &keys, &[2.], 1, 4, StoredDType::F32);
    let denominator = 1.0 + (-2.0_f64).exp() + (-4.0_f64).exp() + 1.0;
    let numerator = 2.0 + (-4.0_f64).exp() * -2.0;
    assert!(
        (f64::from(out[0]) - numerator / denominator).abs() < 1e-6,
        "{} vs {}",
        out[0],
        numerator / denominator
    );
    assert_eq!(&out[1..], &[0., 0., 0.]);
}

#[test]
fn the_sink_is_not_scaled_by_the_attention_scale() {
    let q = [0.; 4];
    let keys = [1., 1., 1., 1.];
    let unscaled = run_sink(&mut cpu(), &q, &keys, &[2.], 1, 4, StoredDType::F32);
    let scaled = run_sink(&mut cpu(), &q, &keys, &[1.], 1, 4, StoredDType::F32);
    let want_unscaled = 1.0 / (1.0 + (2.0_f32).exp());
    let want_scaled = 1.0 / (1.0 + (1.0_f32).exp());
    assert!((unscaled[0] - want_unscaled).abs() < 1e-6);
    assert!((scaled[0] - want_scaled).abs() < 1e-6);
    assert_ne!(unscaled[0].to_bits(), scaled[0].to_bits());
}

#[test]
fn every_head_uses_its_own_sink() {
    let q = [0.; 8];
    let keys = [1., 1., 1., 1.];
    let out = run_sink(
        &mut cpu(),
        &q,
        &keys,
        &[-100., 100.],
        2,
        4,
        StoredDType::F32,
    );
    same_bits(&out[..4], &[1.; 4], "head 0 keeps the key");
    same_bits(&out[4..], &[0.; 4], "head 1 is dominated by its sink");
}

#[test]
fn bf16_sinks_equal_f32_sinks_of_the_same_values() {
    let sinks = [0.5_f32, -1.25, 2.0];
    let f = sink_fixture("bf16", 3, 8, 2);
    let a = run_sink(
        &mut cpu(),
        &f.q,
        &f.key_rows,
        &sinks,
        3,
        8,
        StoredDType::F32,
    );
    let b = run_sink(
        &mut cpu(),
        &f.q,
        &f.key_rows,
        &sinks,
        3,
        8,
        StoredDType::Bf16,
    );
    same_bits(&a, &b, "bf16 vs f32 sinks");
}

#[test]
fn sink_attention_matches_the_independent_f32_oracle_bit_for_bit_and_f64_closely() {
    for f in sink_fixtures() {
        let out = run_sink(
            &mut cpu(),
            &f.q,
            &f.key_rows,
            &f.sinks,
            f.heads as u64,
            f.head_dim as u64,
            StoredDType::F32,
        );
        same_bits(
            &out,
            &oracle_sink_attention(&f.q, &f.key_rows, &f.sinks, f.heads, f.head_dim),
            f.name,
        );
        let exact = f64_sink_attention(&f.q, &f.key_rows, &f.sinks, f.heads, f.head_dim);
        for (a, e) in out.iter().zip(exact) {
            assert!(
                (f64::from(*a) - e).abs() <= 1e-5 * (1.0 + e.abs()),
                "{}: {a} vs {e}",
                f.name
            );
        }
    }
}

#[test]
fn sink_attention_accumulation_starts_from_positive_zero() {
    // 0 + p * (-0) = +0, so a negative-zero key component becomes +0 / den = +0.
    let out = run_sink(
        &mut cpu(),
        &[0.; 4],
        &[-0.0; 4],
        &[0.],
        1,
        4,
        StoredDType::F32,
    );
    same_bits(&out, &[0.0; 4], "positive zero accumulator");
}

#[test]
fn sink_attention_propagates_non_finite_values() {
    let keys = [1., 1., 1., 1.];
    let q_nan = [f32::NAN, 0., 0., 0.];
    let out = run_sink(&mut cpu(), &q_nan, &keys, &[0.], 1, 4, StoredDType::F32);
    assert!(out.iter().all(|v| v.is_nan()), "NaN query: {out:?}");
    let q = [f32::NAN, 0., 0., 0., 0., 0., 0., 0.];
    let out = run_sink(&mut cpu(), &q, &keys, &[0., 0.], 2, 4, StoredDType::F32);
    assert!(out[..4].iter().all(|v| v.is_nan()));
    assert!(out[4..].iter().all(|v| v.is_finite()));
    let key_nan = [f32::NAN, 1., 1., 1.];
    let out = run_sink(
        &mut cpu(),
        &[1.; 4],
        &key_nan,
        &[0.],
        1,
        4,
        StoredDType::F32,
    );
    assert!(out.iter().all(|v| v.is_nan()), "NaN key: {out:?}");
    let out = run_sink(
        &mut cpu(),
        &[1.; 4],
        &keys,
        &[f32::NAN],
        1,
        4,
        StoredDType::F32,
    );
    assert!(out.iter().all(|v| v.is_nan()), "NaN sink: {out:?}");
    // An infinite score makes score - max = inf - inf = NaN.
    let out = run_sink(
        &mut cpu(),
        &[f32::INFINITY, 0., 0., 0.],
        &keys,
        &[0.],
        1,
        4,
        StoredDType::F32,
    );
    assert!(out.iter().all(|v| v.is_nan()), "infinite score: {out:?}");
}

#[test]
fn sink_attention_geometry_rejects_zero_overflow_and_unsupported_dtypes() {
    let p = NumericalPrimitive::SinkAttention;
    use NumericalGeometryFailure::*;
    geometry_failure(
        SinkAttentionGeometry::new(0, 4, 1, StoredDType::F32),
        p,
        ZeroDimension,
    );
    geometry_failure(
        SinkAttentionGeometry::new(1, 0, 1, StoredDType::F32),
        p,
        ZeroDimension,
    );
    geometry_failure(
        SinkAttentionGeometry::new(1, 4, 0, StoredDType::F32),
        p,
        KeyCount,
    );
    geometry_failure(
        SinkAttentionGeometry::new(u64::MAX, 2, 1, StoredDType::F32),
        p,
        Overflow,
    );
    geometry_failure(
        SinkAttentionGeometry::new(1, 1 << 62, 4, StoredDType::F32),
        p,
        Overflow,
    );
    geometry_failure(
        SinkAttentionGeometry::new(1, 4, 1 << 62, StoredDType::F32),
        p,
        Overflow,
    );
    for dtype in [StoredDType::F16, StoredDType::I8, StoredDType::F8E4M3] {
        assert!(matches!(
            SinkAttentionGeometry::new(1, 4, 1, dtype),
            Err(BackendError::SinkDType { dtype: actual }) if actual == dtype
        ));
    }
    let g = ok(SinkAttentionGeometry::new(2, 8, 3, StoredDType::Bf16));
    assert_eq!(
        (
            g.heads(),
            g.head_dimension(),
            g.keys(),
            g.query_bytes(),
            g.key_bytes(),
            g.sink_bytes()
        ),
        (2, 8, 3, 64, 96, 4)
    );
    assert_eq!(g.sink_dtype(), StoredDType::Bf16);
    assert_eq!(g.scale().to_bits(), ((8.0_f64).powf(-0.5) as f32).to_bits());
}

fn assert_rejects_wrong_spans<F>(inputs: &[usize], mut call: F)
where
    F: FnMut(
        &mut ReferenceDeviceMemory,
        Vec<DeviceAllocationView<'_, ReferenceAllocation>>,
        DeviceAllocationViewMut<'_, ReferenceAllocation>,
    ) -> Result<(), BackendError>,
{
    let output_bytes = inputs[inputs.len() - 1] as u64;
    for changed in 0..inputs.len() {
        for misaligned in [false, true] {
            let mut b = cpu();
            let allocations: Vec<_> = inputs
                .iter()
                .map(|n| allocation_of(&mut b, *n + 8))
                .collect();
            let mut out = allocations_out(&mut b, output_bytes);
            let before = ok(b.probe().timeline()).len();
            let spans: Vec<(u64, u64)> = inputs
                .iter()
                .enumerate()
                .map(|(i, n)| {
                    if i == changed && changed < inputs.len() - 1 {
                        if misaligned {
                            (1, *n as u64)
                        } else {
                            (0, *n as u64 - 4)
                        }
                    } else {
                        (0, *n as u64)
                    }
                })
                .collect();
            let mut views: Vec<_> = spans
                .iter()
                .enumerate()
                .map(|(i, (o, n))| ok(DeviceAllocationView::new(&allocations[i], *o, *n)))
                .collect();
            let (o, n) = if changed == inputs.len() - 1 {
                if misaligned {
                    (1, output_bytes)
                } else {
                    (0, output_bytes - 4)
                }
            } else {
                (0, output_bytes)
            };
            views.pop();
            let result = call(
                &mut b,
                views,
                ok(DeviceAllocationViewMut::new(&mut out, o, n)),
            );
            assert!(result.is_err(), "operand {changed} misaligned={misaligned}");
            assert_eq!(
                ok(b.probe().timeline()).len(),
                before,
                "rejected before any work"
            );
            assert_eq!(
                ok(b.read_allocation_bytes(&out, 0, output_bytes + 8)),
                vec![0xaa; output_bytes as usize + 8]
            );
        }
    }
}

fn allocation_of(b: &mut ReferenceDeviceMemory, bytes: usize) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(bytes as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, &vec![0; bytes]));
    a
}

fn allocations_out(b: &mut ReferenceDeviceMemory, bytes: u64) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(bytes + 8));
    ok(b.populate_device_allocation_from_host(&mut a, 0, &vec![0xaa; bytes as usize + 8]));
    a
}

#[test]
fn every_operand_span_must_be_exact_and_aligned() {
    let rms = ok(UnweightedRmsGeometry::new(2, 4, 1e-6));
    assert_rejects_wrong_spans(&[32, 32], |b, v, out| {
        let mut v = v.into_iter();
        b.execute_unweighted_rms_normalization(ok(v.next().ok_or("input")), rms, out)
    });
    let rope = ok(TailRotaryGeometry::new(2, 8, 4, 100., None, 1, false));
    assert_rejects_wrong_spans(&[64, 64], |b, v, out| {
        let mut v = v.into_iter();
        b.execute_tail_rotary(ok(v.next().ok_or("input")), rope, out)
    });
    let sink = ok(SinkAttentionGeometry::new(2, 4, 3, StoredDType::F32));
    assert_rejects_wrong_spans(&[32, 48, 8, 32], |b, v, out| {
        let mut v = v.into_iter();
        let (q, k, s) = (
            ok(v.next().ok_or("q")),
            ok(v.next().ok_or("k")),
            ok(v.next().ok_or("s")),
        );
        b.execute_sink_attention(q, k, s, sink, out)
    });
    let bf16_sink = ok(SinkAttentionGeometry::new(2, 4, 3, StoredDType::Bf16));
    assert_rejects_wrong_spans(&[32, 48, 4, 32], |b, v, out| {
        let mut v = v.into_iter();
        let (q, k, s) = (
            ok(v.next().ok_or("q")),
            ok(v.next().ok_or("k")),
            ok(v.next().ok_or("s")),
        );
        b.execute_sink_attention(q, k, s, bf16_sink, out)
    });
}

#[test]
fn a_foreign_device_operand_is_rejected_before_any_work() {
    let mut b = cpu();
    let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
    let g = ok(UnweightedRmsGeometry::new(1, 4, 1e-6));
    let foreign = allocation_of(&mut other, 16);
    let mut out = allocation_of(&mut b, 16);
    let before = ok(b.probe().timeline()).len();
    let result = b.execute_unweighted_rms_normalization(
        ok(DeviceAllocationView::new(&foreign, 0, 16)),
        g,
        ok(DeviceAllocationViewMut::new(&mut out, 0, 16)),
    );
    assert!(matches!(
        result,
        Err(BackendError::AllocationDeviceMismatch { .. })
    ));
    assert_eq!(ok(b.probe().timeline()).len(), before);
}

fn fault_probe(primitive: NumericalPrimitive, operation: NumericalExecutionOperation) {
    let plan = match operation {
        NumericalExecutionOperation::Execute => {
            ReferenceFaultPlan::new().fail_numerical_on_call(primitive, 1)
        }
        NumericalExecutionOperation::Synchronize => ReferenceFaultPlan::new().fail_wait_on_call(4),
    };
    let mut b = ReferenceDeviceMemory::with_fault_plan(plan);
    let input = upload(&mut b, &bytes(&[1.0; 8]));
    let sinks = upload(&mut b, &bytes(&[0.0; 2]));
    let mut out = upload(&mut b, &[0xaa; 32]);
    let result = match primitive {
        NumericalPrimitive::UnweightedRmsNormalization => {
            let g = ok(UnweightedRmsGeometry::new(2, 4, 1e-6));
            match operation {
                NumericalExecutionOperation::Execute => b.execute_unweighted_rms_normalization(
                    view(&input),
                    g,
                    ok(DeviceAllocationViewMut::new(&mut out, 0, 32)),
                ),
                NumericalExecutionOperation::Synchronize => b.wait(),
            }
        }
        NumericalPrimitive::TailRotary => {
            let g = ok(TailRotaryGeometry::new(2, 4, 2, 100., None, 1, false));
            match operation {
                NumericalExecutionOperation::Execute => b.execute_tail_rotary(
                    view(&input),
                    g,
                    ok(DeviceAllocationViewMut::new(&mut out, 0, 32)),
                ),
                NumericalExecutionOperation::Synchronize => b.wait(),
            }
        }
        NumericalPrimitive::SinkAttention => {
            let g = ok(SinkAttentionGeometry::new(2, 4, 1, StoredDType::F32));
            match operation {
                NumericalExecutionOperation::Execute => b.execute_sink_attention(
                    view(&input),
                    ok(DeviceAllocationView::new(&input, 0, 16)),
                    view(&sinks),
                    g,
                    ok(DeviceAllocationViewMut::new(&mut out, 0, 32)),
                ),
                NumericalExecutionOperation::Synchronize => b.wait(),
            }
        }
        other => panic!("not a latent primitive: {other:?}"),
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
                    call: 4
                })
            ),
            "{primitive:?} {operation:?}: {result:?}"
        ),
    }
    if operation == NumericalExecutionOperation::Execute {
        assert_eq!(
            ok(b.read_allocation_bytes(&out, 0, out.byte_len())),
            vec![0xaa; 32],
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
fn every_new_primitive_honours_the_fault_plan_for_execute_and_synchronize() {
    for primitive in [
        NumericalPrimitive::UnweightedRmsNormalization,
        NumericalPrimitive::TailRotary,
        NumericalPrimitive::SinkAttention,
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
fn the_journal_records_completed_calls_with_allocation_offset_and_length() {
    let mut b = cpu();
    let _ = run_rms(&mut b, &[1., 2., 3., 4.], 1, 4, 1e-6);
    let _ = run_rotary(&mut b, &[1., 2., 3., 4.], 1, 4, 2, 100., None, 1, false);
    let _ = run_sink(&mut b, &[1.; 4], &[1.; 4], &[0.], 1, 4, StoredDType::F32);
    let events = ok(b.probe().timeline());
    for (primitive, bytes) in [
        (NumericalPrimitive::UnweightedRmsNormalization, 16),
        (NumericalPrimitive::TailRotary, 16),
        (NumericalPrimitive::SinkAttention, 16),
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
