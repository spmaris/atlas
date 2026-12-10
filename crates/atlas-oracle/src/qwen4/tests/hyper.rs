use super::super::hyper_connection::{HyperWeights, hyper_mix, hyper_residual};
use super::super::math::{Mat, Precision, Summation, sigmoid};
use super::{assert_close, tiny_config};

fn weights(inject: &[f32]) -> HyperWeights {
    // hidden 4, hc 2: bundle 8, lowrank 2. down = 0 -> mixing coefficient 0.5.
    HyperWeights {
        norm: vec![0.0; 8],
        down: Mat::from_f32(2, 8, &[0.0; 16]),
        up: Mat::from_f32(8, 2, &[0.0; 16]),
        inject: Some(Mat::from_f32(2, 8, inject)),
    }
}

#[test]
fn mix_is_the_mean_of_coefficient_times_normed_streams() {
    let cfg = tiny_config(&|_| {});
    let h = [1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
    let mix = hyper_mix(
        &cfg,
        &weights(&[0.0; 16]),
        &h,
        true,
        Precision::F32,
        Summation::Sequential,
    );
    // Stream 0 and 1 are proportional, so both normalise to the same vector.
    let inv = 1.0 / (7.5_f32 + 1e-6).sqrt();
    let normed = [1.0 * inv, 2.0 * inv, 3.0 * inv, 4.0 * inv];
    let expect: Vec<f32> = normed.iter().map(|v| 0.5 * v).collect(); // mean(0.5 n, 0.5 n)
    assert_close(&mix.mixed, &expect, 1e-5);
    // inject weights 0 -> 2 * sigmoid(0) = 1 for each stream
    assert_close(&mix.inject, &[1.0, 1.0], 1e-6);
}

#[test]
fn inject_divides_by_hc_inside_the_sigmoid() {
    let cfg = tiny_config(&|_| {});
    let h = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
    let inv = 1.0 / (7.5_f32 + 1e-6).sqrt();
    let normed = [1.0 * inv, 2.0 * inv, 3.0 * inv, 4.0 * inv];
    let mut inject = [0.0_f32; 16];
    inject[0] = 1.0; // stream 0 sees n0
    inject[8 + 7] = 1.0; // stream 1 sees the last element of its stream
    let mix = hyper_mix(
        &cfg,
        &weights(&inject),
        &h,
        true,
        Precision::F32,
        Summation::Sequential,
    );
    let expect = [
        2.0 * sigmoid(normed[0] / 2.0),
        2.0 * sigmoid(normed[3] / 2.0),
    ];
    assert_close(&mix.inject, &expect, 1e-5);
    let last = hyper_mix(
        &cfg,
        &weights(&inject),
        &h,
        false,
        Precision::F32,
        Summation::Sequential,
    );
    assert!(last.inject.is_empty());
}

#[test]
fn residual_scales_the_block_output_per_stream() {
    let cfg = tiny_config(&|_| {});
    let h = [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
    let out = [1.0, 2.0, 3.0, 4.0];
    let next = hyper_residual(&cfg, &h, &out, &[1.0, 0.5], Precision::F32);
    assert_eq!(next, [2.0, 3.0, 4.0, 5.0, 2.5, 3.0, 3.5, 4.0]);
}
