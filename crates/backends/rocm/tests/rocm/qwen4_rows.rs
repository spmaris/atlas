//! The batched Qwen4 row calls (`Qwen4RowsBackend`) equal one single call per
//! item, bit for bit: the draft input's norms, sums and projections and the
//! draft head's batched BF16 experts.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::{RocmAllocation, RocmDeviceMemory};
use atlas_core::{ActivationPrecision, StoredDType, Summation};
use atlas_testkit::ok;

const PRECISION: ActivationPrecision = ActivationPrecision::Bf16;

fn inputs(b: &mut RocmDeviceMemory, count: usize, features: u64, seed: u64) -> Vec<RocmAllocation> {
    (0..count)
        .map(|n| upload(b, &f32_bytes(&lcg(seed + n as u64, features as usize, 3.0))))
        .collect()
}

fn read_all(b: &mut RocmDeviceMemory, outs: &[RocmAllocation], features: u64) -> Vec<Vec<f32>> {
    outs.iter()
        .map(|o| read_f32(b, o, features as usize))
        .collect()
}

fn same(name: &str, got: &[Vec<f32>], want: &[Vec<f32>]) {
    assert_eq!(got.len(), want.len(), "{name}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        let d = diff(&format!("{name} [{k}]"), g, w);
        assert_eq!(d.exact, d.total, "{name} [{k}]");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_linear_pairs_equal_one_linear_per_pair() {
    let mut gpu = open_gpu();
    // (columns, rows, matrices, pairs): expert gate/up and down, the draft
    // projections, odd shapes and more pairs than one launch table holds.
    let shapes = [
        (2048, 512, 8, 16),
        (512, 2048, 8, 16),
        (64, 64, 2, 70),
        (70, 33, 3, 5),
    ];
    for summation in [Summation::Sequential, Summation::Parallel] {
        gpu.set_summation(summation);
        for (columns, rows, matrices, pairs) in shapes {
            let xs = inputs(&mut gpu, pairs, columns, 11);
            // Each matrix holds two `rows` slices; pair `n` reads slice `n % 2`.
            let weights: Vec<_> = (0..matrices)
                .map(|m| {
                    upload(
                        &mut gpu,
                        &bf16_bytes(&lcg(m as u64 + 5, (2 * rows * columns) as usize, 1.0)),
                    )
                })
                .collect();
            let slice = rows * columns * 2;
            let pick = |n: usize| (&weights[n % matrices], (n as u64 / 3) % 2 * slice);
            let mut batched: Vec<_> = (0..pairs).map(|_| zeros(&mut gpu, rows * 4)).collect();
            let mut single: Vec<_> = (0..pairs).map(|_| zeros(&mut gpu, rows * 4)).collect();
            {
                let views: Vec<_> = xs.iter().map(|x| view(x, columns * 4)).collect();
                let mut segments: Vec<_> = batched
                    .iter_mut()
                    .enumerate()
                    .map(|(n, out)| {
                        let (w, at) = pick(n);
                        SequentialLinearSegment {
                            weights: view_at(w, at, slice),
                            row_scales: None,
                            output_features: rows,
                            output: view_mut(out, rows * 4),
                        }
                    })
                    .collect();
                ok(gpu.execute_sequential_linear_pairs(
                    &views,
                    &mut segments,
                    columns,
                    StoredDType::Bf16,
                    PRECISION,
                ));
            }
            for (n, out) in single.iter_mut().enumerate() {
                let (w, at) = pick(n);
                ok(gpu.execute_sequential_linear(
                    view(&xs[n], columns * 4),
                    view_at(w, at, slice),
                    None,
                    columns,
                    rows,
                    StoredDType::Bf16,
                    PRECISION,
                    view_mut(out, rows * 4),
                ));
            }
            let name = format!("{summation:?} {columns}x{rows} x{pairs}");
            same(
                &name,
                &read_all(&mut gpu, &batched, rows),
                &read_all(&mut gpu, &single, rows),
            );
        }
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_rms_rows_equal_rms_then_bf16_rounding() {
    let mut gpu = open_gpu();
    for (features, count) in [(2048, 5), (32, 70), (8, 3)] {
        let xs = inputs(&mut gpu, count, features, 21);
        let w = upload(&mut gpu, &f32_bytes(&lcg(4, (2 * features) as usize, 1.0)));
        let at = |n: usize| (n as u64 % 2) * features * 4;
        let mut batched: Vec<_> = (0..count).map(|_| zeros(&mut gpu, features * 4)).collect();
        let mut single: Vec<_> = (0..count).map(|_| zeros(&mut gpu, features * 4)).collect();
        {
            let views: Vec<_> = xs.iter().map(|x| view(x, features * 4)).collect();
            let weights: Vec<_> = (0..count)
                .map(|n| view_at(&w, at(n), features * 4))
                .collect();
            let mut outs: Vec<_> = batched
                .iter_mut()
                .map(|o| view_mut(o, features * 4))
                .collect();
            ok(gpu.execute_rms_normalization_rows(
                &views,
                &weights,
                features,
                StoredDType::F32,
                1e-6,
                PRECISION,
                &mut outs,
            ));
        }
        for (n, out) in single.iter_mut().enumerate() {
            let input = view(&xs[n], features * 4);
            ok(gpu.execute_rms_normalization(
                input,
                view_at(&w, at(n), features * 4),
                features,
                StoredDType::F32,
                1e-6,
                view_mut(out, features * 4),
            ));
            ok(gpu.execute_bf16_rounding(
                view_mut(out, features * 4),
                ok(Bf16RoundingGeometry::new(features)),
            ));
        }
        let name = format!("rms {features} x{count}");
        same(
            &name,
            &read_all(&mut gpu, &batched, features),
            &read_all(&mut gpu, &single, features),
        );
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_glu_and_add_rows_equal_one_call_per_item() {
    let mut gpu = open_gpu();
    for (features, count, per) in [(512, 16, 1), (2048, 8, 4), (8, 70, 2), (33, 6, 3)] {
        let a = inputs(&mut gpu, count, features, 31);
        let b = inputs(&mut gpu, count, features, 41);
        let lefts: Vec<_> = a.iter().map(|x| view(x, features * 4)).collect();
        let rights: Vec<_> = b.iter().map(|x| view(x, features * 4)).collect();
        // GLU: one output per item.
        let mut glu: Vec<_> = (0..count).map(|_| zeros(&mut gpu, features * 4)).collect();
        {
            let mut outs: Vec<_> = glu.iter_mut().map(|o| view_mut(o, features * 4)).collect();
            ok(gpu.execute_rounded_glu_rows(&lefts, &rights, features, PRECISION, &mut outs));
        }
        let mut want = Vec::new();
        for n in 0..count {
            let mut out = zeros(&mut gpu, features * 4);
            ok(gpu.execute_rounded_glu(
                lefts[n].reborrow(),
                rights[n].reborrow(),
                features,
                PRECISION,
                view_mut(&mut out, features * 4),
            ));
            want.push(read_f32(&mut gpu, &out, features as usize));
        }
        same(
            &format!("glu {features} x{count}"),
            &read_all(&mut gpu, &glu, features),
            &want,
        );
        // Add: `per` results in turn in each output.
        let mut add: Vec<_> = (0..count / per)
            .map(|_| zeros(&mut gpu, per as u64 * features * 4))
            .collect();
        {
            let mut outs: Vec<_> = add
                .iter_mut()
                .map(|o| view_mut(o, per as u64 * features * 4))
                .collect();
            ok(gpu.execute_rounded_add_rows(&lefts, &rights, features, PRECISION, &mut outs));
        }
        let mut want = Vec::new();
        for n in 0..count / per * per {
            let mut out = zeros(&mut gpu, features * 4);
            ok(gpu.execute_rounded_add(
                lefts[n].reborrow(),
                rights[n].reborrow(),
                features,
                PRECISION,
                view_mut(&mut out, features * 4),
            ));
            want.push(read_f32(&mut gpu, &out, features as usize));
        }
        let got: Vec<Vec<f32>> = read_all(&mut gpu, &add, per as u64 * features)
            .iter()
            .flat_map(|o| {
                o.chunks(features as usize)
                    .map(<[f32]>::to_vec)
                    .collect::<Vec<_>>()
            })
            .collect();
        same(&format!("add {features} x{count} per {per}"), &got, &want);
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_weighted_accumulate_rows_equal_calls_in_order() {
    let mut gpu = open_gpu();
    // Accumulator part counts: the head's eight experts per row, uneven
    // lists, and more accumulators and parts than one launch table holds.
    let cases: [&[usize]; 4] = [&[8, 8], &[8; 4], &[1, 0, 5, 30], &[7; 20]];
    for (case, counts) in cases.iter().enumerate() {
        let features = 2048;
        let total: usize = counts.iter().sum();
        let parts = inputs(&mut gpu, total, features, 51);
        let weights: Vec<f32> = lcg(case as u64 + 61, total, 1.0);
        let mut batched = inputs(&mut gpu, counts.len(), features, 71);
        let mut single = inputs(&mut gpu, counts.len(), features, 71);
        let views: Vec<_> = parts.iter().map(|p| view(p, features * 4)).collect();
        {
            let mut outs: Vec<_> = batched
                .iter_mut()
                .map(|o| view_mut(o, features * 4))
                .collect();
            ok(gpu.execute_rounded_weighted_accumulate_rows(
                &views, &weights, counts, features, PRECISION, &mut outs,
            ));
        }
        let mut next = 0;
        for (acc, count) in single.iter_mut().zip(counts.iter()) {
            for n in next..next + count {
                ok(gpu.execute_rounded_weighted_accumulate(
                    views[n].reborrow(),
                    weights[n],
                    features,
                    PRECISION,
                    view_mut(acc, features * 4),
                ));
            }
            next += count;
        }
        let name = format!("accumulate {counts:?}");
        same(
            &name,
            &read_all(&mut gpu, &batched, features),
            &read_all(&mut gpu, &single, features),
        );
    }
}
