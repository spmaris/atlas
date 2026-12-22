//! The device expert selection against a plain host selection: the ids and
//! weight bits `execute_routed_experts_rows` leaves in `selection`, over
//! candidate counts on both sides of the one-wave limit, every `top_k`, and
//! logits with ties across the cut and zero probabilities.

use crate::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

/// Hidden and intermediate width of the one expert every candidate shares.
const WIDTH: u64 = 512;

/// The host selection: softmax with the exponential rounded from f64 and an
/// index-order sum, the `top_k` most probable with ties to the lower id,
/// weights renormalised in rank order and rounded to BF16. Returned by
/// ascending id.
fn select(logits: &[f32], top_k: usize) -> Vec<(u32, u32)> {
    let max = logits.iter().fold(f32::NEG_INFINITY, |m, l| m.max(*l));
    let exps: Vec<f32> = logits
        .iter()
        .map(|l| f64::from(l - max).exp() as f32)
        .collect();
    let total = exps.iter().fold(0.0_f32, |s, e| s + e);
    let p: Vec<f32> = exps.iter().map(|e| e / total).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|a, b| p[*b].total_cmp(&p[*a]).then(a.cmp(b)));
    order.truncate(top_k);
    let denominator = order.iter().fold(0.0_f32, |s, i| s + p[*i]);
    let mut chosen: Vec<(u32, u32)> = order
        .iter()
        .map(|&i| {
            let bits = (p[i] / denominator).to_bits();
            let rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000;
            (i as u32, rounded)
        })
        .collect();
    chosen.sort_unstable();
    chosen
}

/// Router logits of one token each, `candidates` values per row.
fn patterns(candidates: usize, top_k: usize) -> Vec<(&'static str, Vec<f32>)> {
    let n = candidates;
    let seed = (n * 17 + top_k) as u64;
    let random = lcg(seed, n, 6.0);
    let pick = |scale: usize, i: usize| (random[i].abs() * scale as f32) as usize;
    let row = |f: &dyn Fn(usize) -> f32| (0..n).map(f).collect::<Vec<f32>>();
    vec![
        ("distinct", random.clone()),
        ("three levels", row(&|i| (pick(7, i) % 3) as f32)),
        ("all equal", row(&|_| 1.5)),
        (
            "tie across the cut",
            row(&|i| if i + 1 < top_k { 5.0 } else { 2.0 }),
        ),
        (
            "tie at the high ids",
            row(&|i| if i + top_k + 2 >= n { 3.0 } else { -1.0 }),
        ),
        (
            "equal keys 32 apart",
            row(&|i| if i % 32 == 7 { 4.0 } else { random[i] / 8.0 }),
        ),
        (
            "signed zeros",
            row(&|i| if i % 3 == 0 { -0.0 } else { 0.0 }),
        ),
        (
            "zero probabilities",
            row(&|i| if i == n / 2 { 0.0 } else { -1000.0 }),
        ),
        (
            "negative infinity",
            row(&|i| {
                if i % 5 == 2 {
                    random[i]
                } else {
                    f32::NEG_INFINITY
                }
            }),
        ),
        (
            "denormal probabilities",
            row(&|i| {
                if i == n - 1 {
                    0.0
                } else {
                    -90.0 - random[i].abs() * 2.0
                }
            }),
        ),
        ("ascending", row(&|i| i as f32 / 64.0)),
        ("descending", row(&|i| -(i as f32) / 64.0)),
        ("wide range", row(&|i| random[i] * 12.0)),
    ]
}

/// The ids and weight bits the device leaves for `rows` tokens of `logits`.
fn device(
    gpu: &mut RocmDeviceMemory,
    table: &PackedExpertTable<<RocmDeviceMemory as DeviceMemoryBackend>::Allocation>,
    top_k: usize,
    logits: &[f32],
    rows: usize,
) -> Vec<Vec<(u32, u32)>> {
    let scores = upload(gpu, &f32_bytes(logits));
    let input = zeros(gpu, WIDTH * 4);
    let selection_bytes = (rows * top_k * 8) as u64;
    let mut selection = zeros(gpu, selection_bytes);
    let mut activations: Vec<_> = (0..rows)
        .map(|_| zeros(gpu, top_k as u64 * WIDTH * 4))
        .collect();
    let mut outputs: Vec<_> = (0..rows).map(|_| zeros(gpu, WIDTH * 4)).collect();
    {
        let inputs: Vec<_> = (0..rows).map(|_| view(&input, WIDTH * 4)).collect();
        let mut av: Vec<_> = activations
            .iter_mut()
            .map(|a| view_mut(a, top_k as u64 * WIDTH * 4))
            .collect();
        let mut ov: Vec<_> = outputs.iter_mut().map(|y| view_mut(y, WIDTH * 4)).collect();
        ok(gpu.execute_routed_experts_rows(
            view(&scores, logits.len() as u64 * 4),
            table,
            top_k,
            &inputs,
            WIDTH,
            WIDTH,
            ActivationPrecision::Bf16,
            view_mut(&mut selection, selection_bytes),
            &mut av,
            &mut ov,
            None,
        ));
    }
    ok(gpu.wait());
    let words: Vec<u32> = read_f32(gpu, &selection, rows * top_k * 2)
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let (ids, weights) = words.split_at(rows * top_k);
    let chosen = ids
        .chunks(top_k)
        .zip(weights.chunks(top_k))
        .map(|(i, w)| i.iter().copied().zip(w.iter().copied()).collect())
        .collect();
    for mut a in [scores, input, selection]
        .into_iter()
        .chain(activations)
        .chain(outputs)
    {
        ok(gpu.release_device_allocation(&mut a));
    }
    chosen
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn qwen4_route_selection_matches_the_host_selection() {
    let mut gpu = open_gpu();
    let codes = upload(&mut gpu, &vec![0x21; (WIDTH * WIDTH) as usize]);
    let scales = upload(&mut gpu, &vec![0; (WIDTH * WIDTH / 8) as usize]);
    let tensor_scale = upload(&mut gpu, &f32_bytes(&[1.0]));
    let mut selections = 0;
    for candidates in [1, 2, 3, 5, 31, 33, 63, 97, 130, 254, 255, 256, 257, 301] {
        for top_k in 1..=MAX_PACKED_ROUTED_EXPERTS.min(candidates) {
            let matrix = |elements: u64| PackedMatrixViews {
                codes: view(&codes, elements / 2),
                block_scales: view(&scales, elements / 16),
                tensor_scale: view(&tensor_scale, 4),
            };
            let experts: Vec<_> = (0..candidates)
                .map(|_| PackedExpertViews {
                    gate_up: matrix(2 * WIDTH * WIDTH),
                    down: matrix(WIDTH * WIDTH),
                })
                .collect();
            let built = ok(gpu.packed_expert_table(&experts, WIDTH, WIDTH, top_k));
            let Some(mut table) = built else {
                panic!("no expert table for {candidates} candidates, top_k {top_k}");
            };
            let cases = patterns(candidates, top_k);
            let logits: Vec<f32> = cases.iter().flat_map(|(_, row)| row.clone()).collect();
            let got = device(&mut gpu, &table, top_k, &logits, cases.len());
            for ((name, row), chosen) in cases.iter().zip(got) {
                assert_eq!(
                    chosen,
                    select(row, top_k),
                    "{name}: candidates {candidates} top_k {top_k}"
                );
                selections += 1;
            }
            ok(gpu.release_device_allocation(&mut table.allocation));
        }
    }
    println!("{selections} selections matched");
}
