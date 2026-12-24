use atlas_testkit::gguf_writer::f16_bits_to_f32;

use super::*;

#[test]
fn every_f16_pattern_converts_as_the_test_reference_does() {
    for bits in 0..=u16::MAX {
        let (actual, expected) = (f16_to_f32(bits), f16_bits_to_f32(bits));
        assert!(
            actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "{bits:#06x}"
        );
    }
}

/// The product of an 8-bit code and an 11-bit significand is exact in F32.
#[test]
fn every_code_times_every_finite_scale_is_exact() {
    for bits in 0..=u16::MAX {
        let scale = f16_to_f32(bits);
        if !scale.is_finite() {
            continue;
        }
        for code in i8::MIN..=i8::MAX {
            let product = f32::from(code) * scale;
            assert_eq!(f64::from(product), f64::from(code) * f64::from(scale));
        }
    }
}
