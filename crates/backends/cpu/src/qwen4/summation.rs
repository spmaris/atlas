use atlas_core::{SUMMATION_GROUP, SUMMATION_LANES, Summation};

/// Adds `terms` in the order `summation` names: one left-to-right chain from
/// +0.0, or the fixed parallel order of `parallel_sum`.
pub(crate) fn ordered_sum(summation: Summation, terms: impl Iterator<Item = f32>) -> f32 {
    match summation {
        Summation::Sequential => {
            let mut acc = 0.0_f32;
            for term in terms {
                acc += term;
            }
            acc
        }
        Summation::Parallel => parallel_sum(terms),
    }
}

/// Term `k` joins lane `(k / SUMMATION_GROUP) % SUMMATION_LANES` (every lane
/// starts at +0.0 and adds its terms in increasing `k`); the lanes are then
/// combined by the adjacent pairwise tree `((a0 + a1) + (a2 + a3)) + ...`.
pub(crate) fn parallel_sum(terms: impl Iterator<Item = f32>) -> f32 {
    let mut lanes = [0.0_f32; SUMMATION_LANES];
    for (k, term) in terms.enumerate() {
        lanes[(k / SUMMATION_GROUP) % SUMMATION_LANES] += term;
    }
    combine_lanes(lanes)
}

/// `parallel_sum` of the products `weight * input` where every lane takes
/// each product with one fused multiply-add, `lane = weight.mul_add(input,
/// lane)`, as the int8 dense kernels do: the product is not rounded alone.
pub(crate) fn parallel_dot_fused(terms: impl Iterator<Item = (f32, f32)>) -> f32 {
    let mut lanes = [0.0_f32; SUMMATION_LANES];
    for (k, (weight, input)) in terms.enumerate() {
        let lane = &mut lanes[(k / SUMMATION_GROUP) % SUMMATION_LANES];
        *lane = weight.mul_add(input, *lane);
    }
    combine_lanes(lanes)
}

fn combine_lanes(mut lanes: [f32; SUMMATION_LANES]) -> f32 {
    let mut stride = 1;
    while stride < SUMMATION_LANES {
        let mut lane = 0;
        while lane < SUMMATION_LANES {
            lanes[lane] += lanes[lane + stride];
            lane += 2 * stride;
        }
        stride *= 2;
    }
    lanes[0]
}

#[cfg(test)]
mod tests {
    use super::{ordered_sum, parallel_dot_fused, parallel_sum};
    use atlas_core::Summation;

    fn terms(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_mul(2_654_435_761);
                ((x >> 8) % 2001) as f32 / 250.0 - 4.0
            })
            .collect()
    }

    #[test]
    fn parallel_sum_equals_the_oracle_for_every_length() {
        for n in [0, 1, 7, 8, 9, 255, 256, 257, 2048, 8192, 8193] {
            let t = terms(n);
            let want = atlas_oracle::qwen4::math::parallel_sum(&t);
            assert_eq!(
                parallel_sum(t.iter().copied()).to_bits(),
                want.to_bits(),
                "n={n}"
            );
            let parallel = ordered_sum(Summation::Parallel, t.iter().copied());
            assert_eq!(parallel.to_bits(), want.to_bits(), "n={n}");
            let sequential = atlas_oracle::qwen4::math::sum(&t);
            let got = ordered_sum(Summation::Sequential, t.iter().copied());
            assert_eq!(got.to_bits(), sequential.to_bits(), "n={n}");
        }
    }

    #[test]
    fn parallel_dot_fused_equals_the_oracle_for_every_length() {
        for n in [0, 1, 7, 8, 9, 255, 256, 257, 2048, 8193] {
            let x = terms(n);
            let codes: Vec<i8> = (0..n)
                .map(|i| ((i * 7919 % 255) as i32 - 127) as i8)
                .collect();
            let want = atlas_oracle::qwen4::math::parallel_dot_fused(&codes, &x);
            let got = parallel_dot_fused(codes.iter().zip(&x).map(|(c, v)| (f32::from(*c), *v)));
            assert_eq!(got.to_bits(), want.to_bits(), "n={n}");
        }
    }
}
