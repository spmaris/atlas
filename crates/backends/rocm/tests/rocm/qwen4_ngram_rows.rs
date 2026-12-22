//! The n-gram embedding of several tokens in one call against one call per token, bit for bit:
//! one token of each of several streams, and consecutive tokens of one stream.
use super::qwen4_int8::{PRECISIONS, exact, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

/// One layer's weights: key and value codes or stored floats (with their scales when int8), then the
/// key, query and conv norms and the conv taps.
struct Weights<A> {
    key: A,
    value: A,
    scales: Option<(A, A)>,
    norms: [A; 3],
    conv: A,
}

fn weights<A: DeviceAllocation>(
    w: &Weights<A>,
    g: NgramEmbeddingGeometry,
) -> NgramEmbeddingWeights<'_, A> {
    let (width, h, e, k) = (g.width(), g.hidden(), g.embed_dim(), g.conv_kernel());
    let element = if g.weight_dtype() == StoredDType::F32 {
        4
    } else {
        2
    };
    let matrix = if w.scales.is_some() { 1 } else { element };
    NgramEmbeddingWeights {
        key: view(&w.key, width * e * matrix),
        key_scale: w.scales.as_ref().map(|(ks, _)| view(ks, width * 4)),
        value: view(&w.value, h * e * matrix),
        value_scale: w.scales.as_ref().map(|(_, vs)| view(vs, h * 4)),
        norm_key: view(&w.norms[0], width * element),
        norm_query: view(&w.norms[1], width * element),
        norm_conv: view(&w.norms[2], width * element),
        conv: view(&w.conv, width * k * element),
    }
}

fn stored(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// Three consecutive tokens of `count` streams, each stream with its own history, through one call per
/// token and through one rows call per step; every output and final history must match bit for bit.
fn compare<B: Dev + NgramEmbeddingExecutionBackend>(
    b: &mut B,
    (s, h, e, k, d): (u64, u64, u64, u64, u64),
    count: usize,
    dtype: StoredDType,
    quantized: bool,
) {
    let width = s * h;
    for precision in PRECISIONS {
        let g = ok(NgramEmbeddingGeometry::new(
            s, h, e, k, d, 1e-6, precision, dtype,
        ));
        let w = if quantized {
            let (key, value) = (int8(1, width, e), int8(2, h, e));
            Weights {
                key: upload(b, &key.codes),
                value: upload(b, &value.codes),
                scales: Some((upload(b, &key.scales), upload(b, &value.scales))),
                norms: [3, 4, 5]
                    .map(|seed| upload(b, &stored(&lcg(seed, width as usize, 0.5), dtype))),
                conv: upload(b, &stored(&lcg(6, (width * k) as usize, 0.7), dtype)),
            }
        } else {
            Weights {
                key: upload(b, &stored(&lcg(1, (width * e) as usize, 0.1), dtype)),
                value: upload(b, &stored(&lcg(2, (h * e) as usize, 0.1), dtype)),
                scales: None,
                norms: [3, 4, 5]
                    .map(|seed| upload(b, &stored(&lcg(seed, width as usize, 0.5), dtype))),
                conv: upload(b, &stored(&lcg(6, (width * k) as usize, 0.7), dtype)),
            }
        };
        let history_bytes = (k - 1) * d * width * 4;
        let mut single: Vec<_> = (0..count).map(|_| zeros(b, history_bytes)).collect();
        let mut joined: Vec<_> = (0..count).map(|_| zeros(b, history_bytes)).collect();
        for token in 0..3_u64 {
            let seed = |n: usize, base: u64| base + 100 * token + n as u64;
            let streams: Vec<_> = (0..count)
                .map(|n| upload(b, &f32_bytes(&lcg(seed(n, 1000), width as usize, 2.0))))
                .collect();
            let all: Vec<f32> = (0..count)
                .flat_map(|n| lcg(seed(n, 5000), e as usize, 1.0))
                .collect();
            let rows = upload(b, &f32_bytes(&all));
            let mut expected = Vec::new();
            for (n, history) in single.iter_mut().enumerate() {
                let mut out = zeros(b, width * 4);
                ok(b.execute_ngram_embedding(
                    view(&streams[n], width * 4),
                    view_at(&rows, n as u64 * e * 4, e * 4),
                    weights(&w, g),
                    g,
                    view_mut(history, history_bytes),
                    view_mut(&mut out, width * 4),
                ));
                expected.push(read_f32(b, &out, width as usize));
            }
            let mut outs: Vec<_> = (0..count).map(|_| zeros(b, width * 4)).collect();
            {
                let sources: Vec<_> = streams.iter().map(|x| view(x, width * 4)).collect();
                let inputs: Vec<_> = (0..count)
                    .map(|n| view_at(&rows, n as u64 * e * 4, e * 4))
                    .collect();
                let mut states: Vec<_> = joined
                    .iter_mut()
                    .map(|x| view_mut(x, history_bytes))
                    .collect();
                let mut targets: Vec<_> = outs.iter_mut().map(|x| view_mut(x, width * 4)).collect();
                let shared = weights(&w, g);
                ok(b.execute_ngram_embedding_rows(
                    &sources,
                    &inputs,
                    &shared,
                    g,
                    &mut states,
                    &mut targets,
                ));
            }
            for (n, out) in outs.iter().enumerate() {
                let name = format!(
                    "ngram_rows {s}x{h} e{e} x{count} [{n}] t{token} {dtype:?} int8={quantized} {precision:?}"
                );
                exact(&name, &read_f32(b, out, width as usize), &expected[n]);
            }
        }
        for (n, (one, rows)) in single.iter().zip(&joined).enumerate() {
            let name = format!(
                "ngram_rows history {s}x{h} x{count} [{n}] {dtype:?} int8={quantized} {precision:?}"
            );
            let count = (history_bytes / 4) as usize;
            exact(&name, &read_f32(b, rows, count), &read_f32(b, one, count));
        }
    }
}

/// Consecutive tokens of one stream through one call per token and through two chunk calls of
/// `count` tokens in a row, so the second starts from the history the first left.
fn compare_chunk<B: Dev + NgramEmbeddingExecutionBackend>(
    b: &mut B,
    (s, h, e, k, d): (u64, u64, u64, u64, u64),
    count: usize,
    dtype: StoredDType,
    quantized: bool,
    precision: ActivationPrecision,
) {
    let width = s * h;
    let g = ok(NgramEmbeddingGeometry::new(
        s, h, e, k, d, 1e-6, precision, dtype,
    ));
    let w = if quantized {
        let (key, value) = (int8(1, width, e), int8(2, h, e));
        Weights {
            key: upload(b, &key.codes),
            value: upload(b, &value.codes),
            scales: Some((upload(b, &key.scales), upload(b, &value.scales))),
            norms: [3, 4, 5].map(|seed| upload(b, &stored(&lcg(seed, width as usize, 0.5), dtype))),
            conv: upload(b, &stored(&lcg(6, (width * k) as usize, 0.7), dtype)),
        }
    } else {
        Weights {
            key: upload(b, &stored(&lcg(1, (width * e) as usize, 0.1), dtype)),
            value: upload(b, &stored(&lcg(2, (h * e) as usize, 0.1), dtype)),
            scales: None,
            norms: [3, 4, 5].map(|seed| upload(b, &stored(&lcg(seed, width as usize, 0.5), dtype))),
            conv: upload(b, &stored(&lcg(6, (width * k) as usize, 0.7), dtype)),
        }
    };
    let history_bytes = (k - 1) * d * width * 4;
    let elements = (history_bytes / 4) as usize;
    let start = f32_bytes(&lcg(7, elements, 1.0));
    let (mut single, mut joined) = (upload(b, &start), upload(b, &start));
    for pass in 0..2_u64 {
        let seed = |n: usize, base: u64| base + 10_000 * pass + n as u64;
        let streams: Vec<_> = (0..count)
            .map(|n| upload(b, &f32_bytes(&lcg(seed(n, 1000), width as usize, 2.0))))
            .collect();
        let all: Vec<f32> = (0..count)
            .flat_map(|n| lcg(seed(n, 50_000), e as usize, 1.0))
            .collect();
        let rows = upload(b, &f32_bytes(&all));
        let mut expected = Vec::new();
        for (n, streams) in streams.iter().enumerate() {
            let mut out = zeros(b, width * 4);
            ok(b.execute_ngram_embedding(
                view(streams, width * 4),
                view_at(&rows, n as u64 * e * 4, e * 4),
                weights(&w, g),
                g,
                view_mut(&mut single, history_bytes),
                view_mut(&mut out, width * 4),
            ));
            expected.push(read_f32(b, &out, width as usize));
        }
        let mut outs: Vec<_> = (0..count).map(|_| zeros(b, width * 4)).collect();
        {
            let sources: Vec<_> = streams.iter().map(|x| view(x, width * 4)).collect();
            let inputs: Vec<_> = (0..count)
                .map(|n| view_at(&rows, n as u64 * e * 4, e * 4))
                .collect();
            let mut targets: Vec<_> = outs.iter_mut().map(|x| view_mut(x, width * 4)).collect();
            let shared = weights(&w, g);
            ok(b.execute_ngram_embedding_chunk(
                &sources,
                &inputs,
                &shared,
                g,
                view_mut(&mut joined, history_bytes),
                &mut targets,
            ));
        }
        let what = format!(
            "{s}x{h} e{e} k{k} d{d} x{count} pass{pass} {dtype:?} int8={quantized} {precision:?}"
        );
        for (n, out) in outs.iter().enumerate() {
            let name = format!("ngram_chunk {what} [{n}]");
            exact(&name, &read_f32(b, out, width as usize), &expected[n]);
        }
        let name = format!("ngram_chunk history {what}");
        let want = read_f32(b, &single, elements);
        exact(&name, &read_f32(b, &joined, elements), &want);
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_qwen4_ngram_chunk_matches_the_single_token_call() {
    let mut gpu = open_gpu();
    // Real shape; a narrow aligned one with a long history; one the chunk kernels refuse.
    for shape in [
        (4_u64, 2048_u64, 2048_u64, 4_u64, 3_u64),
        (2, 9, 16, 3, 5),
        (2, 9, 7, 3, 2),
    ] {
        for count in [1, 2, 3, 16, 37, 64, 512] {
            for precision in PRECISIONS {
                compare_chunk(&mut gpu, shape, count, StoredDType::Bf16, true, precision);
            }
        }
        for count in [3, 37] {
            compare_chunk(
                &mut gpu,
                shape,
                count,
                StoredDType::F32,
                true,
                ActivationPrecision::Bf16,
            );
            compare_chunk(
                &mut gpu,
                shape,
                count,
                StoredDType::Bf16,
                false,
                ActivationPrecision::Bf16,
            );
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_qwen4_ngram_rows_match_the_single_token_call() {
    let mut gpu = open_gpu();
    for shape in [(2_u64, 9_u64, 7_u64, 3_u64, 2_u64), (4, 2048, 2048, 4, 3)] {
        for count in [1, 2, 5, 16, 17] {
            for (dtype, quantized) in [
                (StoredDType::Bf16, true),
                (StoredDType::Bf16, false),
                (StoredDType::F32, true),
            ] {
                compare(&mut gpu, shape, count, dtype, quantized);
            }
        }
    }
}
