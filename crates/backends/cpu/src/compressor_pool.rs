use atlas_backend::CompressorPoolGeometry;

pub(crate) fn reference_compressor_pool(
    g: CompressorPoolGeometry,
    values: &[f32],
    scores: &[f32],
    bias: &[f32],
) -> Vec<f32> {
    let ratio = g.ratio() as usize;
    let width = g.width() as usize;
    let mut out = Vec::with_capacity(width);
    let mut exps = Vec::with_capacity(ratio);
    for c in 0..width {
        let mut max = f32::NEG_INFINITY;
        for r in 0..ratio {
            max = max.max(scores[r * width + c] + bias[r * width + c]);
        }
        exps.clear();
        for r in 0..ratio {
            exps.push((scores[r * width + c] + bias[r * width + c] - max).exp());
        }
        let mut total = 0.0_f32;
        for e in &exps {
            total += e;
        }
        let mut pooled = 0.0_f32;
        for r in 0..ratio {
            pooled += values[r * width + c] * (exps[r] / total);
        }
        out.push(pooled);
    }
    out
}
