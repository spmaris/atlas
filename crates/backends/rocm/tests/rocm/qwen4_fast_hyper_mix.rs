//! The fast int8 hyper mix against the quantised formula on the host, across launches, and against the exact kernels.

use super::qwen4_int8::{Int8, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, LinearArithmetic, StoredDType, Summation};
use atlas_testkit::ok;

const COUNTS: [usize; 7] = [1, 16, 17, 64, 65, 512, 513];
const STREAMS: usize = 4;
const EPSILON: f32 = 1e-6;
const GUARD: u64 = 16;
const FILL: u8 = 0xab;

type Buffer = <RocmDeviceMemory as DeviceMemoryBackend>::Allocation;

/// The mixed output and the inject rows of one bundle; the latter empty without inject.
type Row = (Vec<f32>, Vec<f32>);

struct Case {
    hidden: usize,
    rank: usize,
    precision: ActivationPrecision,
    dtype: StoredDType,
    norm: Vec<f32>,
    down: Int8,
    up: Int8,
    buffers: [Buffer; 6],
}

/// To the nearest BF16, ties to even, as the kernels round.
fn bf16(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits(((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) << 16)
}

fn pack(values: &[f32], dtype: StoredDType) -> Vec<u8> {
    if dtype == StoredDType::F32 {
        f32_bytes(values)
    } else {
        bf16_bytes(values)
    }
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn case(
    gpu: &mut RocmDeviceMemory,
    (hidden, rank): (usize, usize),
    precision: ActivationPrecision,
    dtype: StoredDType,
) -> Case {
    let width = STREAMS * hidden;
    let mut norm = lcg(2, width, 0.5);
    if dtype == StoredDType::Bf16 {
        // What the BF16 upload keeps of each value.
        norm.iter_mut()
            .for_each(|w| *w = f32::from_bits(w.to_bits() & 0xffff_0000));
    }
    let down = int8(3, rank as u64, width as u64);
    let up = int8(4, width as u64, rank as u64);
    let inject = lcg(5, STREAMS * width, 0.05);
    let buffers = [
        upload(gpu, &pack(&norm, dtype)),
        upload(gpu, &down.codes),
        upload(gpu, &down.scales),
        upload(gpu, &up.codes),
        upload(gpu, &up.scales),
        upload(gpu, &pack(&inject, dtype)),
    ];
    Case {
        hidden,
        rank,
        precision,
        dtype,
        norm,
        down,
        up,
        buffers,
    }
}

/// The shape and precisions of the model.
fn model_case(gpu: &mut RocmDeviceMemory) -> Case {
    let (precision, dtype) = (ActivationPrecision::Bf16, StoredDType::Bf16);
    case(gpu, (2048, 256), precision, dtype)
}

impl Case {
    fn geometry(&self) -> LowRankHyperGeometry {
        ok(LowRankHyperGeometry::new(
            STREAMS as u64,
            self.hidden as u64,
            self.rank as u64,
            EPSILON,
            self.precision,
            self.dtype,
        ))
    }

    fn weights(&self) -> LowRankHyperWeights<'_, Buffer> {
        let (width, rank) = ((STREAMS * self.hidden) as u64, self.rank as u64);
        let element = if self.dtype == StoredDType::F32 { 4 } else { 2 };
        let [norm, down, down_scale, up, up_scale, _] = &self.buffers;
        LowRankHyperWeights {
            norm: view(norm, width * element),
            down: view(down, rank * width),
            down_scale: Some(view(down_scale, rank * 4)),
            up: view(up, width * rank),
            up_scale: Some(view(up_scale, width * 4)),
        }
    }

    fn inject_weights(&self) -> DeviceAllocationView<'_, Buffer> {
        let element = if self.dtype == StoredDType::F32 { 4 } else { 2 };
        view(
            &self.buffers[5],
            (STREAMS * STREAMS * self.hidden) as u64 * element,
        )
    }

    /// In sixteenths: a norm's sum of squares is then exact in any order, so the host quantises the kernel's values.
    fn inputs(&self, count: usize) -> Vec<Vec<f32>> {
        (0..count)
            .map(|n| {
                let mut x = lcg(11 + n as u64, STREAMS * self.hidden, 4.0);
                x.iter_mut()
                    .for_each(|v| *v = (*v * 16.0).round_ties_even() / 16.0);
                x
            })
            .collect()
    }
}

/// An output of `length` floats between guard bytes.
fn guarded(gpu: &mut RocmDeviceMemory, length: usize) -> Buffer {
    upload(gpu, &vec![FILL; length * 4 + 2 * GUARD as usize])
}

fn inside(buffer: &mut Buffer, length: usize) -> DeviceAllocationViewMut<'_, Buffer> {
    ok(DeviceAllocationViewMut::new(
        buffer,
        GUARD,
        length as u64 * 4,
    ))
}

fn read_guarded(gpu: &mut RocmDeviceMemory, buffer: &Buffer, length: usize) -> Vec<f32> {
    let bytes = gpu.read(buffer, length as u64 * 4 + 2 * GUARD);
    let (head, rest) = bytes.split_at(GUARD as usize);
    let (body, tail) = rest.split_at(length * 4);
    assert!(
        head.iter().chain(tail).all(|b| *b == FILL),
        "guard bytes changed"
    );
    floats(body)
}

/// One rows call over all of `xs`.
fn run(gpu: &mut RocmDeviceMemory, case: &Case, xs: &[Vec<f32>], inject: bool) -> Vec<Row> {
    let uploads: Vec<_> = xs.iter().map(|x| upload(gpu, &f32_bytes(x))).collect();
    let mut mixed: Vec<_> = xs.iter().map(|_| guarded(gpu, case.hidden)).collect();
    let mut rows: Vec<_> = xs.iter().map(|_| guarded(gpu, STREAMS)).collect();
    {
        let sources: Vec<_> = uploads
            .iter()
            .map(|x| view(x, (STREAMS * case.hidden) as u64 * 4))
            .collect();
        let mut outs: Vec<_> = mixed.iter_mut().map(|m| inside(m, case.hidden)).collect();
        let mut injects: Vec<_> = if inject {
            rows.iter_mut().map(|r| inside(r, STREAMS)).collect()
        } else {
            Vec::new()
        };
        ok(gpu.execute_low_rank_hyper_mix_rows(
            &sources,
            &case.weights(),
            inject.then(|| case.inject_weights()),
            &mut injects,
            case.geometry(),
            &mut outs,
        ));
    }
    ok(gpu.wait());
    mixed
        .iter()
        .zip(&rows)
        .map(|(m, r)| {
            let m = read_guarded(gpu, m, case.hidden);
            let r = if inject {
                read_guarded(gpu, r, STREAMS)
            } else {
                Vec::new()
            };
            (m, r)
        })
        .collect()
}

fn bits(rows: &[Row]) -> Vec<Vec<u32>> {
    rows.iter()
        .map(|(m, r)| m.iter().chain(r).map(|v| v.to_bits()).collect())
        .collect()
}

/// `x` rounded to int8 per 32 columns, and each block's scale.
fn quantise(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0_i8; x.len()];
    let mut d = vec![0.0_f32; x.len().div_ceil(32)];
    for ((block, q), d) in x.chunks(32).zip(q.chunks_mut(32)).zip(&mut d) {
        let a = block.iter().fold(0.0_f32, |a, v| a.max(v.abs()));
        let id = if a > 0.0 { 127.0 / a } else { 0.0 };
        for (v, q) in block.iter().zip(q) {
            *q = (v * id).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        *d = a / 127.0;
    }
    (q, d)
}

/// The block terms added `segment` blocks at a time, and the segments in order.
fn sum(row: &[u8], (q, d): &(Vec<i8>, Vec<f32>), segment: usize) -> f32 {
    let terms: Vec<_> = row
        .chunks(32)
        .zip(q.chunks(32))
        .map(|(w, q)| {
            w.iter()
                .zip(q)
                .map(|(w, q)| i32::from(*w as i8) * i32::from(*q))
                .sum::<i32>()
        })
        .zip(d)
        .collect();
    terms
        .chunks(segment)
        .map(|part| {
            part.iter()
                .fold(0.0_f32, |sum, (dot, d)| (*dot as f32).mul_add(**d, sum))
        })
        .fold(0.0, |sum, part| sum + part)
}

/// Per column the mixed value and the mean size of its stream terms.
fn formula(case: &Case, x: &[f32]) -> Vec<(f32, f32)> {
    let (hidden, rank, width) = (case.hidden, case.rank, STREAMS * case.hidden);
    let round = |v: f32| {
        if case.precision == ActivationPrecision::Bf16 {
            bf16(v)
        } else {
            v
        }
    };
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let streams = STREAMS as f32;
    let hn: Vec<f32> = x
        .chunks(hidden)
        .enumerate()
        .flat_map(|(s, group)| {
            let square: f32 = group.iter().map(|v| v * v).sum();
            let inverse = 1.0 / (square / hidden as f32 + EPSILON).sqrt();
            group
                .iter()
                .zip(&case.norm[s * hidden..])
                .map(move |(v, w)| round(v * inverse * (1.0 + w)))
        })
        .collect();
    let down_scales = floats(&case.down.scales);
    let inputs = quantise(&hn);
    let bottleneck: Vec<f32> = case
        .down
        .codes
        .chunks(width)
        .zip(&down_scales)
        .map(|(row, scale)| {
            let v = round(round(scale * sum(row, &inputs, (width / 32).div_ceil(8) * 2)) / streams);
            round(v * sigmoid(v))
        })
        .collect();
    let up_scales = floats(&case.up.scales);
    let inputs = quantise(&bottleneck);
    (0..hidden)
        .map(|j| {
            let (mut total, mut size) = (0.0_f32, 0.0_f32);
            for s in 0..STREAMS {
                let i = s * hidden + j;
                let row = &case.up.codes[i * rank..(i + 1) * rank];
                let gate = round(sigmoid(round(up_scales[i] * sum(row, &inputs, rank / 32))));
                let term = round(gate * hn[i]);
                total += term;
                size += term.abs();
            }
            (round(total / streams), size / streams)
        })
        .collect()
}

fn fast_gpu() -> RocmDeviceMemory {
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    gpu
}

/// Every count equals the same rows of the longest launch bit for bit, and those equal the formula; the inject rows
/// are the exact ones.
fn check(shape: (usize, usize), precision: ActivationPrecision, dtype: StoredDType) {
    let mut gpu = fast_gpu();
    let case = case(&mut gpu, shape, precision, dtype);
    let xs = case.inputs(COUNTS[COUNTS.len() - 1]);
    let all = run(&mut gpu, &case, &xs, true);
    for n in (0..65).chain([255, 256, 511, 512]) {
        for (j, (got, (want, size))) in all[n].0.iter().zip(formula(&case, &xs[n])).enumerate() {
            assert!(
                (got - want).abs() <= 1e-4 * size + 1e-6,
                "{shape:?} {precision:?} row {n} column {j}: {got} instead of {want}"
            );
        }
    }
    let all = bits(&all);
    for count in COUNTS {
        let got = bits(&run(&mut gpu, &case, &xs[..count], true));
        assert!(got[..] == all[..count], "{shape:?} {precision:?} x{count}");
    }
    // A row's place in the launch does not change its bits either.
    let turned = bits(&run(&mut gpu, &case, &xs[40..57], true));
    assert!(
        turned[..] == all[40..57],
        "{shape:?} {precision:?} rows 40..57"
    );
    let bare = bits(&run(&mut gpu, &case, &xs[..17], false));
    for (n, (bare, full)) in bare.iter().zip(&all).enumerate() {
        assert!(
            bare[..] == full[..case.hidden],
            "{shape:?} {precision:?} no inject row {n}"
        );
    }
    gpu.set_linear_arithmetic(LinearArithmetic::Precise);
    let exact = bits(&run(&mut gpu, &case, &xs[..65], true));
    for (n, (fast, exact)) in all.iter().zip(&exact).enumerate() {
        assert!(
            fast[case.hidden..] == exact[case.hidden..],
            "inject row {n}"
        );
        assert!(
            fast[..case.hidden] != exact[..case.hidden],
            "the fast kernel did not run for row {n}"
        );
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_hyper_mix_matches_the_formula_for_every_count_2048x256() {
    check((2048, 256), ActivationPrecision::Bf16, StoredDType::Bf16);
    check((2048, 256), ActivationPrecision::F32, StoredDType::Bf16);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_hyper_mix_matches_the_formula_for_every_count_256x64() {
    check((256, 64), ActivationPrecision::F32, StoredDType::F32);
    check((48, 192), ActivationPrecision::Bf16, StoredDType::F32);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_hyper_mix_makes_only_the_rows_of_a_non_finite_input_nan() {
    let mut gpu = fast_gpu();
    let case = model_case(&mut gpu);
    let mut xs = case.inputs(100);
    let finite = bits(&run(&mut gpu, &case, &xs, false));
    xs[5][1000] = f32::NAN;
    xs[70][31] = f32::INFINITY;
    xs[99][8191] = f32::NEG_INFINITY;
    let got = run(&mut gpu, &case, &xs, false);
    for (n, (row, was)) in bits(&got).iter().zip(&finite).enumerate() {
        if [5, 70, 99].contains(&n) {
            assert!(got[n].0.iter().all(|v| v.is_nan()), "row {n}");
        } else {
            assert!(row == was, "row {n}");
        }
    }
}

/// The single-bundle entry and the combine-and-mix entry give the bits of the rows entry.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_hyper_mix_is_the_same_through_every_entry() {
    let mut gpu = fast_gpu();
    let case = model_case(&mut gpu);
    let (hidden, width) = (case.hidden, STREAMS * case.hidden);
    let g = case.geometry();
    let x = upload(&mut gpu, &f32_bytes(&lcg(11, width, 4.0)));
    let block = upload(&mut gpu, &f32_bytes(&lcg(12, hidden, 2.0)));
    let gates = upload(&mut gpu, &f32_bytes(&lcg(13, STREAMS, 1.0)));
    let mut combined = zeros(&mut gpu, width as u64 * 4);
    let (mut mixed, mut rows) = (guarded(&mut gpu, hidden), guarded(&mut gpu, STREAMS));
    let mut together = zeros(&mut gpu, width as u64 * 4);
    ok(gpu.execute_low_rank_hyper_combine_mix(
        view(&x, width as u64 * 4),
        view(&block, hidden as u64 * 4),
        view(&gates, STREAMS as u64 * 4),
        g,
        view_mut(&mut together, width as u64 * 4),
        case.weights(),
        Some(HyperInject {
            weights: case.inject_weights(),
            output: inside(&mut rows, STREAMS),
        }),
        g,
        inside(&mut mixed, hidden),
    ));
    ok(gpu.execute_low_rank_hyper_combine(
        view(&x, width as u64 * 4),
        view(&block, hidden as u64 * 4),
        view(&gates, STREAMS as u64 * 4),
        g,
        view_mut(&mut combined, width as u64 * 4),
    ));
    let bundle = read_f32(&mut gpu, &combined, width);
    let folded = read_f32(&mut gpu, &together, width);
    assert_eq!(
        bits(&[(folded, Vec::new())]),
        bits(&[(bundle.clone(), Vec::new())])
    );
    let want = bits(&run(&mut gpu, &case, &[bundle], true));
    let got = (
        read_guarded(&mut gpu, &mixed, hidden),
        read_guarded(&mut gpu, &rows, STREAMS),
    );
    assert_eq!(bits(&[got]), want);
    let (mut mixed, mut rows) = (guarded(&mut gpu, hidden), guarded(&mut gpu, STREAMS));
    ok(gpu.execute_low_rank_hyper_mix(
        view(&combined, width as u64 * 4),
        case.weights(),
        Some(HyperInject {
            weights: case.inject_weights(),
            output: inside(&mut rows, STREAMS),
        }),
        g,
        inside(&mut mixed, hidden),
    ));
    let got = (
        read_guarded(&mut gpu, &mixed, hidden),
        read_guarded(&mut gpu, &rows, STREAMS),
    );
    assert_eq!(bits(&[got]), want);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_precise_hyper_mix_gives_the_exact_bits_after_fast_was_used() {
    let mut gpu = open_gpu();
    gpu.set_summation(Summation::Parallel);
    assert_eq!(gpu.linear_arithmetic(), LinearArithmetic::Precise);
    let case = model_case(&mut gpu);
    let xs = case.inputs(65);
    let exact = bits(&run(&mut gpu, &case, &xs, true));
    gpu.set_linear_arithmetic(LinearArithmetic::Fast);
    let fast = bits(&run(&mut gpu, &case, &xs, true));
    assert_ne!(fast, exact, "the fast kernel did not run");
    gpu.set_linear_arithmetic(LinearArithmetic::Precise);
    assert_eq!(bits(&run(&mut gpu, &case, &xs, true)), exact);
}

/// A rank the up tile does not divide, and the sequential order, stay exact.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_fast_arithmetic_leaves_unserved_hyper_mixes_exact() {
    for (summation, shape) in [
        (Summation::Parallel, (256, 24)),
        (Summation::Sequential, (2048, 256)),
    ] {
        let mut gpu = open_gpu();
        gpu.set_summation(summation);
        let case = case(
            &mut gpu,
            shape,
            ActivationPrecision::Bf16,
            StoredDType::Bf16,
        );
        let xs = case.inputs(65);
        let exact = bits(&run(&mut gpu, &case, &xs, true));
        gpu.set_linear_arithmetic(LinearArithmetic::Fast);
        assert_eq!(
            bits(&run(&mut gpu, &case, &xs, true)),
            exact,
            "{summation:?}"
        );
    }
}
