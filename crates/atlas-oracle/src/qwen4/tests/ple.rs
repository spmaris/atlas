use super::super::math::{Precision, silu};
use super::super::ple::{dilated_conv, signed_sqrt_gate};
use super::super::ple_hash::{PleHash, layer_multipliers, nth_prime_after};
use super::{assert_close, tiny_config};

const M: [i64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

fn real_cfg() -> super::super::config::Qwen4Config {
    tiny_config(&|t| {
        t["vocab_size"] = 248_320.into();
        t["eos_token_id"] = 248_044.into();
        t["ngram_vocab_size_base"] = 10_000_000.into();
        t["split_ngram_parts"] = 128.into();
    })
}

#[test]
fn multipliers_match_the_stored_checkpoint_buffers() {
    assert_eq!(layer_multipliers(248_320, 3, 0, 1234), M);
}

#[test]
fn head_sizes_are_consecutive_primes_from_10000019_with_cumulative_offsets() {
    let hash = PleHash::new(&real_cfg(), 0);
    assert_eq!(hash.multipliers, M);
    assert_eq!(hash.head_sizes.len(), 16);
    assert_eq!(hash.head_sizes[0], 10_000_019);
    assert_eq!(nth_prime_after(9_999_999, 1), 10_000_019);
    for pair in hash.head_sizes.windows(2) {
        assert_eq!(nth_prime_after(pair[0] as u64, 1), pair[1] as u64);
    }
    assert_eq!(hash.head_offsets[0], 0);
    for h in 1..16 {
        assert_eq!(
            hash.head_offsets[h],
            hash.head_offsets[h - 1] + hash.head_sizes[h - 1]
        );
    }
    let total: i64 = hash.head_sizes.iter().sum();
    assert_eq!(total, 160_003_086);
}

fn expected_rows(hash: &PleHash, shifted: [i64; 3]) -> Vec<usize> {
    let two = (shifted[0] * M[0]) ^ (shifted[1] * M[1]);
    let three = two ^ (shifted[2] * M[2]);
    (0..16)
        .map(|h| {
            let mixed = if h < 8 { two } else { three };
            (mixed % hash.head_sizes[h] + hash.head_offsets[h]) as usize
        })
        .collect()
}

#[test]
fn rows_hash_the_shifted_context_and_eos_blocks_older_tokens() {
    let cfg = real_cfg();
    let hash = PleHash::new(&cfg, 0);
    let e = 248_044_u32;
    // Start of sequence: both older slots are eos.
    assert_eq!(
        hash.rows(&cfg, &[e, e, 760]),
        expected_rows(&hash, [760, 248_044, 248_044])
    );
    // Plain history.
    assert_eq!(
        hash.rows(&cfg, &[e, e, 760, 6511, 314]),
        expected_rows(&hash, [314, 6511, 760])
    );
    // An eos at p - 1 blocks both older slots; an eos at p itself is kept.
    assert_eq!(
        hash.rows(&cfg, &[e, e, 5, e, 314]),
        expected_rows(&hash, [314, 248_044, 248_044])
    );
    assert_eq!(
        hash.rows(&cfg, &[e, e, 5, e]),
        expected_rows(&hash, [248_044, 5, 248_044])
    );
    let total = 160_003_086;
    assert!(hash.rows(&cfg, &[e, e, 248_319]).iter().all(|r| *r < total));
}

#[test]
fn dilated_conv_taps_read_t_t_minus_3_t_minus_6_t_minus_9() {
    let hist: Vec<f32> = (1..=9).map(|v| v as f32).collect(); // oldest first, 1 channel
    for (tap, expect) in [(0, 1.0), (1, 4.0), (2, 7.0), (3, 10.0)] {
        let mut conv = [0.0; 4];
        conv[tap] = 1.0;
        let out = dilated_conv(&conv, &hist, &[10.0], 4, 3, Precision::F32);
        assert_close(&out, &[silu(expect)], 1e-6);
    }
}

#[test]
fn gate_is_a_signed_square_root_of_the_scaled_dot() {
    let g = |k: f32| {
        signed_sqrt_gate(
            &[k, 0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0],
            4,
            Precision::F32,
        )
    };
    assert_close(&[g(4.0)], &[2.0_f32.sqrt()], 1e-6);
    assert_close(&[g(-4.0)], &[-(2.0_f32.sqrt())], 1e-6);
    assert_eq!(g(0.0), 0.0);
    assert_close(&[g(2e-8)], &[1e-3], 1e-5); // |g| is floored at 1e-6 first
}
