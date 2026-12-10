use crate::support::{allocation, bytes, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

const HIDDEN: u64 = 64;
const INTER: u64 = 32;

fn v(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn m(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next() as u8).collect()
    }

    fn scales(&mut self, count: usize) -> Vec<u8> {
        (0..count)
            .map(|_| {
                let sign = ((self.next() & 1) as u8) << 7;
                sign | (((self.next() % 11) as u8) << 3) | (self.next() % 8) as u8
            })
            .collect()
    }
}

struct Matrix {
    codes: ReferenceAllocation,
    scales: ReferenceAllocation,
    tensor_scale: ReferenceAllocation,
}

fn matrix(b: &mut ReferenceDeviceMemory, rng: &mut Rng, rows: u64, cols: u64) -> Matrix {
    let tensor = 0.01 + (rng.next() % 100) as f32 / 1000.0;
    Matrix {
        codes: allocation(b, &rng.bytes((rows * cols / 2) as usize)),
        scales: allocation(b, &rng.scales((rows * cols / 16) as usize)),
        tensor_scale: allocation(b, &bytes(&[tensor])),
    }
}

fn views(a: &Matrix) -> PackedMatrixViews<'_, ReferenceAllocation> {
    PackedMatrixViews {
        codes: v(&a.codes),
        block_scales: v(&a.scales),
        tensor_scale: v(&a.tensor_scale),
    }
}

fn product(
    b: &mut ReferenceDeviceMemory,
    x: &ReferenceAllocation,
    w: &Matrix,
    rows: u64,
    cols: u64,
    p: ActivationPrecision,
) -> ReferenceAllocation {
    let mut out = allocation(b, &vec![0; rows as usize * 4]);
    let out_view = m(&mut out);
    ok(b.execute_block_scaled_e2m1_linear(
        v(x),
        v(&w.codes),
        v(&w.scales),
        v(&w.tensor_scale),
        cols,
        rows,
        p,
        out_view,
    ));
    out
}

/// Gate-up halves are taken as separate products over a row-sliced view.
fn half(
    b: &mut ReferenceDeviceMemory,
    x: &ReferenceAllocation,
    w: &Matrix,
    second: bool,
    p: ActivationPrecision,
) -> ReferenceAllocation {
    let rows = INTER;
    let cols = HIDDEN;
    let skip = if second { rows * cols / 2 } else { 0 };
    let skip_scales = if second { rows * cols / 16 } else { 0 };
    let mut out = allocation(b, &vec![0; rows as usize * 4]);
    let out_view = m(&mut out);
    let codes = ok(DeviceAllocationView::new(&w.codes, skip, rows * cols / 2));
    let scales = ok(DeviceAllocationView::new(
        &w.scales,
        skip_scales,
        rows * cols / 16,
    ));
    ok(b.execute_block_scaled_e2m1_linear(
        v(x),
        codes,
        scales,
        v(&w.tensor_scale),
        cols,
        rows,
        p,
        out_view,
    ));
    out
}

struct Fixture {
    b: ReferenceDeviceMemory,
    x: ReferenceAllocation,
    experts: Vec<(Matrix, Matrix)>,
    weights: Vec<f32>,
}

fn fixture(count: usize, seed: u64) -> Fixture {
    let mut b = ReferenceDeviceMemory::new();
    let mut rng = Rng(seed);
    let input: Vec<f32> = (0..HIDDEN)
        .map(|_| f32::from_bits(((rng.next() % 4097) as f32 / 512.0 - 4.0).to_bits() & 0xFFFF_0000))
        .collect();
    let x = allocation(&mut b, &bytes(&input));
    let experts = (0..count)
        .map(|_| {
            (
                matrix(&mut b, &mut rng, 2 * INTER, HIDDEN),
                matrix(&mut b, &mut rng, HIDDEN, INTER),
            )
        })
        .collect();
    let weights = (0..count)
        .map(|_| f32::from_bits(((rng.next() % 1000) as f32 / 1000.0).to_bits() & 0xFFFF_0000))
        .collect();
    Fixture {
        b,
        x,
        experts,
        weights,
    }
}

fn fused(f: &mut Fixture, p: ActivationPrecision) -> Result<Vec<f32>, BackendError> {
    let experts: Vec<_> = f
        .experts
        .iter()
        .map(|(gate_up, down)| PackedExpertViews {
            gate_up: views(gate_up),
            down: views(down),
        })
        .collect();
    let mut activation = allocation(&mut f.b, &vec![0; f.experts.len() * INTER as usize * 4]);
    let mut out = allocation(&mut f.b, &vec![0xFF; HIDDEN as usize * 4]);
    let (av, ov) = (m(&mut activation), m(&mut out));
    f.b.execute_packed_routed_experts(v(&f.x), &experts, &f.weights, HIDDEN, INTER, p, av, ov)?;
    ok(f.b.wait());
    let n = out.byte_len();
    Ok(floats(&ok(f.b.read_allocation_bytes(&out, 0, n))))
}

fn unfused(f: &mut Fixture, p: ActivationPrecision) -> Vec<f32> {
    let mut acc = allocation(&mut f.b, &vec![0; HIDDEN as usize * 4]);
    for ((gate_up, down), weight) in f.experts.iter().zip(&f.weights) {
        let gate = half(&mut f.b, &f.x, gate_up, false, p);
        let up = half(&mut f.b, &f.x, gate_up, true, p);
        let mut act = allocation(&mut f.b, &vec![0; INTER as usize * 4]);
        let act_view = m(&mut act);
        ok(f.b.execute_rounded_glu(v(&gate), v(&up), INTER, p, act_view));
        let contribution = product(&mut f.b, &act, down, HIDDEN, INTER, p);
        let acc_view = m(&mut acc);
        ok(f.b.execute_rounded_weighted_accumulate(v(&contribution), *weight, HIDDEN, p, acc_view));
    }
    ok(f.b.wait());
    let n = acc.byte_len();
    floats(&ok(f.b.read_allocation_bytes(&acc, 0, n)))
}

#[test]
fn fused_experts_equal_the_unfused_sequence_bit_for_bit() {
    for p in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
        for (count, seed) in [(8, 5), (1, 9), (3, 77)] {
            let mut f = fixture(count, seed);
            let want = unfused(&mut f, p);
            let got = ok(fused(&mut f, p));
            assert!(want.iter().any(|y| *y != 0.0), "{p:?} {count}");
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.to_bits(), w.to_bits(), "{p:?} {count}");
            }
        }
    }
}

#[test]
fn refuses_bad_expert_counts_weights_and_spans() {
    let p = ActivationPrecision::Bf16;
    let mut f = fixture(2, 3);
    f.weights.pop();
    assert!(matches!(
        fused(&mut f, p),
        Err(BackendError::NumericalGeometry {
            primitive: NumericalPrimitive::PackedRoutedExperts,
            reason: NumericalGeometryFailure::ExpertCount,
        })
    ));
    let mut f = fixture(2, 3);
    f.weights[1] = f32::NAN;
    assert!(matches!(fused(&mut f, p), Err(BackendError::ExpertScalar)));
    let mut f = fixture(2, 3);
    let (gate_up, _) = &mut f.experts[0];
    gate_up.codes = allocation(&mut f.b, &[0; 15]);
    assert!(matches!(
        fused(&mut f, p),
        Err(BackendError::NumericalSpan { .. })
    ));
}
