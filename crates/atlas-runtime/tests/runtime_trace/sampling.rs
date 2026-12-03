use std::num::NonZeroUsize;

use atlas_core::TokenId;
use atlas_runtime::{
    RuntimeError, SamplingConfig, SamplingError, TokenChoice, TokenSampler, TokenSelection,
    sample_token, select_next_token,
};
use atlas_testkit::ok;

fn config(temperature: f32, top_k: Option<usize>, top_p: Option<f32>, seed: u64) -> SamplingConfig {
    ok(SamplingConfig::new(
        temperature,
        top_k.and_then(NonZeroUsize::new),
        top_p,
        seed,
    ))
}

fn draws(logits: &[f32], config: SamplingConfig, count: usize) -> Vec<u64> {
    let mut sampler = TokenSampler::new(TokenSelection::Sample(config));
    (0..count)
        .map(|_| ok(sampler.next_choice().select(logits)).value())
        .collect()
}

fn softmax(logits: &[f32], temperature: f64) -> Vec<f64> {
    let maximum = logits.iter().copied().fold(f32::MIN, f32::max);
    let weights: Vec<f64> = logits
        .iter()
        .map(|&value| ((f64::from(value) - f64::from(maximum)) / temperature).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|weight| weight / total).collect()
}

const SKEWED: [f32; 6] = [1.0, 3.0, 0.5, 2.5, -1.0, 2.0];

#[test]
fn the_same_seed_gives_the_same_sequence_and_another_seed_differs_on_a_flat_distribution() {
    let flat = [0.0_f32; 16];
    let first = draws(&flat, config(1.0, None, None, 42), 64);
    assert_eq!(first, draws(&flat, config(1.0, None, None, 42), 64));
    assert_ne!(first, draws(&flat, config(1.0, None, None, 43), 64));
}

#[test]
fn top_k_one_a_tiny_top_p_and_a_very_low_temperature_equal_greedy() {
    let greedy = ok(select_next_token(&SKEWED));
    for configuration in [
        config(1.0, Some(1), None, 5),
        config(1.0, None, Some(1.0e-6), 5),
        config(1.0e-4, None, None, 5),
    ] {
        for token in draws(&SKEWED, configuration, 50) {
            assert_eq!(token, greedy.value());
        }
    }
}

#[test]
fn top_k_restricts_the_support_to_the_k_best_ids() {
    let seen: std::collections::BTreeSet<u64> = draws(&SKEWED, config(5.0, Some(3), None, 9), 2000)
        .into_iter()
        .collect();
    assert_eq!(seen, [1, 3, 5].into_iter().collect());
}

#[test]
fn top_p_restricts_the_support_to_the_smallest_prefix_reaching_p() {
    // Probabilities 0.5, 0.3, 0.15, 0.05 in id order 0..4 (ids 1 and 2 swapped
    // in logit order is not needed: they are already descending).
    let logits: Vec<f32> = [0.5_f32, 0.3, 0.15, 0.05].iter().map(|p| p.ln()).collect();
    let seen: std::collections::BTreeSet<u64> =
        draws(&logits, config(1.0, None, Some(0.75), 3), 3000)
            .into_iter()
            .collect();
    // 0.5 < 0.75 <= 0.8: the nucleus is ids 0 and 1.
    assert_eq!(seen, [0, 1].into_iter().collect());
}

#[test]
fn frequencies_over_many_draws_match_the_softmax() {
    let count = 20_000;
    let mut tally = [0_usize; 6];
    for token in draws(&SKEWED, config(1.0, None, None, 11), count) {
        tally[token as usize] += 1;
    }
    for (index, expected) in softmax(&SKEWED, 1.0).into_iter().enumerate() {
        let observed = tally[index] as f64 / count as f64;
        assert!(
            (observed - expected).abs() < 0.02,
            "id {index}: observed {observed}, expected {expected}"
        );
    }
}

#[test]
fn ties_are_resolved_toward_the_lower_id() {
    let tied = [1.0_f32, 5.0, 5.0, 5.0, 0.0];
    // top-k 2 keeps the two lowest tied ids; only they can appear.
    let seen: std::collections::BTreeSet<u64> = draws(&tied, config(1.0, Some(2), None, 1), 500)
        .into_iter()
        .collect();
    assert_eq!(seen, [1, 2].into_iter().collect());
    // A draw of zero takes the first candidate in order: the lowest tied id.
    assert_eq!(
        ok(sample_token(&tied, &config(1.0, None, None, 0), 0.0)),
        TokenId::new(1)
    );
}

#[test]
fn a_draw_near_one_picks_the_last_candidate_and_never_runs_past_the_end() {
    let logits = [2.0_f32, 1.0, 0.0];
    let configuration = config(1.0, None, None, 0);
    assert_eq!(
        ok(sample_token(&logits, &configuration, 1.0 - f64::EPSILON)),
        TokenId::new(2)
    );
    assert_eq!(
        ok(sample_token(&logits, &configuration, 1.0)),
        TokenId::new(2)
    );
}

#[test]
fn non_finite_and_empty_logits_are_refused() {
    let configuration = config(1.0, None, None, 0);
    assert!(matches!(
        sample_token(&[1.0, f32::NAN], &configuration, 0.5),
        Err(RuntimeError::NonFiniteLogit {
            vocabulary_index: 1,
            ..
        })
    ));
    assert!(matches!(
        sample_token(&[f32::INFINITY], &configuration, 0.5),
        Err(RuntimeError::NonFiniteLogit { .. })
    ));
    assert!(matches!(
        sample_token(&[], &configuration, 0.5),
        Err(RuntimeError::EmptyLogitsSelection)
    ));
}

#[test]
fn invalid_configuration_values_are_refused() {
    for temperature in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            SamplingConfig::new(temperature, None, None, 0),
            Err(SamplingError::InvalidTemperature { .. })
        ));
    }
    for top_p in [0.0, -0.5, 1.5, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            SamplingConfig::new(1.0, None, Some(top_p), 0),
            Err(SamplingError::InvalidTopP { .. })
        ));
    }
    assert!(SamplingConfig::new(0.7, NonZeroUsize::new(40), Some(1.0), 0).is_ok());
}

#[test]
fn greedy_never_draws_and_matches_select_next_token() {
    let mut sampler = TokenSampler::new(TokenSelection::default());
    assert_eq!(sampler.next_choice(), TokenChoice::Greedy);
    assert_eq!(
        ok(TokenChoice::Greedy.select(&SKEWED)),
        ok(select_next_token(&SKEWED))
    );
}
