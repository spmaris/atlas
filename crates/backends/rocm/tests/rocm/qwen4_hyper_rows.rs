//! The hyper-connection mix of several bundles equals one mix per bundle, bit for bit.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

/// (rows call, one call per bundle) outputs: mixed then inject per bundle.
fn both<B: Dev + LowRankHyperConnectionExecutionBackend>(
    b: &mut B,
    (streams, hidden, rank): (u64, u64, u64),
    bundles: usize,
    inject: bool,
    dtype: StoredDType,
) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let width = streams * hidden;
    let element = if dtype == StoredDType::F32 { 4 } else { 2 };
    let g = ok(LowRankHyperGeometry::new(
        streams,
        hidden,
        rank,
        1e-6,
        ActivationPrecision::Bf16,
        dtype,
    ));
    let xs: Vec<_> = (0..bundles)
        .map(|n| upload(b, &f32_bytes(&lcg(11 + n as u64, width as usize, 4.0))))
        .collect();
    let norm = upload(b, &pack(&lcg(2, width as usize, 0.5), dtype));
    let down = upload(b, &pack(&lcg(3, (rank * width) as usize, 0.05), dtype));
    let up = upload(b, &pack(&lcg(4, (width * rank) as usize, 0.5), dtype));
    let inj = upload(b, &pack(&lcg(5, (streams * width) as usize, 0.05), dtype));
    let weights = LowRankHyperWeights {
        norm: view(&norm, width * element),
        down: view(&down, rank * width * element),
        up: view(&up, width * rank * element),
    };
    let mut results = Vec::new();
    for together in [true, false] {
        let mut mixed: Vec<_> = (0..bundles).map(|_| zeros(b, hidden * 4)).collect();
        let mut coefficients: Vec<_> = (0..bundles).map(|_| zeros(b, streams * 4)).collect();
        let sources: Vec<_> = xs.iter().map(|x| view(x, width * 4)).collect();
        let mut outs: Vec<_> = mixed.iter_mut().map(|m| view_mut(m, hidden * 4)).collect();
        let mut injects: Vec<_> = if inject {
            coefficients
                .iter_mut()
                .map(|c| view_mut(c, streams * 4))
                .collect()
        } else {
            Vec::new()
        };
        let inject_weights = inject.then(|| view(&inj, streams * width * element));
        if together {
            ok(b.execute_low_rank_hyper_mix_rows(
                &sources,
                &weights,
                inject_weights,
                &mut injects,
                g,
                &mut outs,
            ));
        } else {
            for (n, (x, out)) in sources.iter().zip(outs.iter_mut()).enumerate() {
                let site = match (&inject_weights, injects.get_mut(n)) {
                    (Some(w), Some(o)) => Some(HyperInject {
                        weights: w.reborrow(),
                        output: o.reborrow(),
                    }),
                    _ => None,
                };
                let one = LowRankHyperWeights {
                    norm: weights.norm.reborrow(),
                    down: weights.down.reborrow(),
                    up: weights.up.reborrow(),
                };
                ok(b.execute_low_rank_hyper_mix(x.reborrow(), one, site, g, out.reborrow()));
            }
        }
        drop((outs, injects));
        let mut got: Vec<_> = mixed
            .iter()
            .map(|m| read_f32(b, m, hidden as usize))
            .collect();
        if inject {
            got.extend(
                coefficients
                    .iter()
                    .map(|c| read_f32(b, c, streams as usize)),
            );
        }
        results.push(got);
    }
    let single = results.pop().unwrap_or_default();
    (results.pop().unwrap_or_default(), single)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_hyper_mix_rows_equal_one_mix_per_bundle() {
    let mut gpu = open_gpu();
    for summation in [Summation::Sequential, Summation::Parallel] {
        gpu.set_summation(summation);
        for shape in [(4, 2048, 256), (4, 2048, 24), (2, 8, 3), (4, 70, 5)] {
            for bundles in [1, 3, 8, 11] {
                for inject in [true, false] {
                    for dtype in [StoredDType::Bf16, StoredDType::F32] {
                        let (got, want) = both(&mut gpu, shape, bundles, inject, dtype);
                        assert_eq!(got.len(), want.len());
                        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                            let name = format!(
                                "{summation:?} {shape:?} x{bundles} inject {inject} {dtype:?} [{k}]"
                            );
                            let d = diff(&name, g, w);
                            assert_eq!(d.exact, d.total, "{name}");
                        }
                    }
                }
            }
        }
    }
}
