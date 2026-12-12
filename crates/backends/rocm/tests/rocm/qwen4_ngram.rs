use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

struct Case {
    streams: u64,
    hidden: u64,
    embed: u64,
    kernel: u64,
    dilation: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
}

/// Four consecutive tokens; returns every output and the final history.
fn run<B: Dev + NgramEmbeddingExecutionBackend>(b: &mut B, c: &Case) -> Vec<Vec<f32>> {
    let (s, h, e, k, d) = (c.streams, c.hidden, c.embed, c.kernel, c.dilation);
    let width = (s * h) as usize;
    let element = if c.dtype == StoredDType::F32 { 4 } else { 2 };
    let pack = |v: &[f32]| {
        if c.dtype == StoredDType::F32 {
            f32_bytes(v)
        } else {
            bf16_bytes(v)
        }
    };
    let g = ok(NgramEmbeddingGeometry::new(
        s,
        h,
        e,
        k,
        d,
        1e-6,
        c.precision,
        c.dtype,
    ));
    let key = upload(b, &pack(&lcg(1, width * e as usize, 0.1)));
    let value = upload(b, &pack(&lcg(2, (h * e) as usize, 0.1)));
    let nk = upload(b, &pack(&lcg(3, width, 0.5)));
    let nq = upload(b, &pack(&lcg(4, width, 0.5)));
    let nc = upload(b, &pack(&lcg(5, width, 0.5)));
    let conv = upload(b, &pack(&lcg(6, width * k as usize, 0.7)));
    let history_bytes = (k - 1) * d * width as u64 * 4;
    let mut history = zeros(b, history_bytes);
    let mut outputs = Vec::new();
    for token in 0..4_u64 {
        let streams = upload(b, &f32_bytes(&lcg(10 + token, width, 2.0)));
        let rows = upload(b, &f32_bytes(&lcg(20 + token, e as usize, 1.0)));
        let mut out = zeros(b, width as u64 * 4);
        ok(b.execute_ngram_embedding(
            view(&streams, width as u64 * 4),
            view(&rows, e * 4),
            NgramEmbeddingWeights {
                key: view(&key, width as u64 * e * element),
                key_scale: None,
                value: view(&value, h * e * element),
                value_scale: None,
                norm_key: view(&nk, width as u64 * element),
                norm_query: view(&nq, width as u64 * element),
                norm_conv: view(&nc, width as u64 * element),
                conv: view(&conv, width as u64 * k * element),
            },
            g,
            view_mut(&mut history, history_bytes),
            view_mut(&mut out, width as u64 * 4),
        ));
        outputs.push(read_f32(b, &out, width));
    }
    outputs.push(read_f32(b, &history, (history_bytes / 4) as usize));
    outputs
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_ngram_embedding_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for (streams, hidden, embed, kernel, dilation) in [
        (2_u64, 9_u64, 7_u64, 3_u64, 2_u64),
        (4, 130, 50, 4, 1),
        (4, 2048, 2048, 4, 3),
    ] {
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let case = Case {
                    streams,
                    hidden,
                    embed,
                    kernel,
                    dilation,
                    dtype,
                    precision,
                };
                let g = run(&mut gpu, &case);
                let c = run(&mut cpu, &case);
                for (i, (gv, cv)) in g.iter().zip(&c).enumerate() {
                    let tag = format!(
                        "ngram {streams}x{hidden} e{embed} k{kernel} d{dilation} {dtype:?} {precision:?} #{i}"
                    );
                    let d = diff(&tag, gv, cv);
                    assert!(d.max_abs <= 1e-3, "{tag}");
                }
            }
        }
    }
}
