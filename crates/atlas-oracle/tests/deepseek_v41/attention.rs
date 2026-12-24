//! The sink attention over more rows than one step of the kernel visits; the
//! tiny checkpoint has fewer.
use atlas_oracle::config::NumericsMode::F32;
use atlas_oracle::deepseek_v41::attention::sink_attention;

/// `sum(exp(s) row) / (sum(exp(s)) + exp(sink))` in f64.
fn direct(query: &[f32], rows: &[Vec<f32>], sink: f32, scale: f32) -> Vec<f64> {
    let mut total = f64::from(sink).exp();
    let mut output = vec![0.0_f64; query.len()];
    for row in rows {
        let score: f64 = query
            .iter()
            .zip(row)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let share = (score * f64::from(scale)).exp();
        total += share;
        for (value, x) in output.iter_mut().zip(row) {
            *value += share * f64::from(*x);
        }
    }
    output.into_iter().map(|value| value / total).collect()
}

#[test]
fn blocks_of_rows_give_the_plain_softmax_with_sink() {
    let query = [1.5, -0.5, 2.0, 0.25];
    // The scores rise and fall, so the running maximum moves in some blocks
    // and stays in others.
    let rows: Vec<Vec<f32>> = (0..200)
        .map(|row| {
            let angle = row as f32 * 0.03;
            vec![3.0 * angle.sin(), angle.cos(), angle.sin(), 0.5]
        })
        .collect();
    for count in [1, 64, 65, 128, 200] {
        let borrowed: Vec<&[f32]> = rows[..count].iter().map(Vec::as_slice).collect();
        for sink in [-3.0, 0.0, 4.0] {
            let output = sink_attention(&query, &borrowed, sink, 0.5, F32);
            let expected = direct(&query, &rows[..count], sink, 0.5);
            for (a, b) in output.iter().zip(expected) {
                assert!((f64::from(*a) - b).abs() < 1e-5, "{count} {sink}: {a} {b}");
            }
        }
    }
}

#[test]
fn without_rows_only_the_sink_is_left() {
    assert_eq!(sink_attention(&[1.0, 2.0], &[], 0.0, 0.5, F32), [0.0, 0.0]);
}
