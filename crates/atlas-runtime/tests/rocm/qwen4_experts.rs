//! The fused routed experts on ROCm against the CPU reference: bit-equal for
//! random packed experts at the model shape, at an odd small shape and with
//! unaligned code views, one token at a time and several tokens per launch.

use atlas_backend::{
    BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceDiscovery, DeviceId,
    DeviceSelection, PackedExpertViews, PackedMatrixViews, PackedRoutedExpertsBackend,
    select_device,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

/// Test-only readback, an inherent method on each backend.
trait Readback: PackedRoutedExpertsBackend {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError>;
}

impl Readback for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

impl Readback for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation, length: u64) -> Result<Vec<u8>, BackendError> {
        self.read_allocation_bytes(a, 0, length)
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }
}

struct Matrix {
    codes: Vec<u8>,
    scales: Vec<u8>,
    tensor_scale: Vec<u8>,
}

fn matrix(rng: &mut Rng, rows: usize, cols: usize) -> Matrix {
    Matrix {
        codes: (0..rows * cols / 2).map(|_| rng.next() as u8).collect(),
        scales: (0..rows * cols / 16)
            .map(|_| {
                // Exponent field 0 (subnormal) to 10, never the NaN encoding.
                let sign = ((rng.next() & 1) as u8) << 7;
                sign | (((rng.next() % 11) as u8) << 3) | (rng.next() % 8) as u8
            })
            .collect(),
        tensor_scale: (0.005 + (rng.next() % 100) as f32 / 4000.0)
            .to_le_bytes()
            .to_vec(),
    }
}

struct Case {
    input: Vec<u8>,
    experts: Vec<(Matrix, Matrix)>,
    weights: Vec<f32>,
}

fn case(seed: u64, hidden: usize, inter: usize, count: usize) -> Case {
    let mut rng = Rng(seed);
    let input = (0..hidden)
        .flat_map(|_| {
            // BF16-representable values in about [-4, 4].
            let value = (rng.next() % 4097) as f32 / 512.0 - 4.0;
            f32::from_bits(value.to_bits() & 0xFFFF_0000).to_le_bytes()
        })
        .collect();
    let experts = (0..count)
        .map(|_| {
            (
                matrix(&mut rng, 2 * inter, hidden),
                matrix(&mut rng, hidden, inter),
            )
        })
        .collect();
    let weights = (0..count)
        .map(|_| f32::from_bits(((rng.next() % 1000) as f32 / 1000.0).to_bits() & 0xFFFF_0000))
        .collect();
    Case {
        input,
        experts,
        weights,
    }
}

type Upload<M> = (<M as atlas_backend::DeviceMemoryBackend>::Allocation, u64);
type Uploaded<M> = (Upload<M>, Upload<M>, Upload<M>, (u64, u64));

fn view<M: Readback>(u: &Upload<M>, length: u64) -> DeviceAllocationView<'_, M::Allocation> {
    ok(DeviceAllocationView::new(&u.0, u.1, length))
}

fn packed<M: Readback>(m: &Uploaded<M>) -> PackedMatrixViews<'_, M::Allocation> {
    PackedMatrixViews {
        codes: view::<M>(&m.0, m.3.0),
        block_scales: view::<M>(&m.1, m.3.1),
        tensor_scale: view::<M>(&m.2, 4),
    }
}

/// Runs the case; every code span is stored `skew` bytes into its allocation.
fn run<M: Readback>(
    memory: &mut M,
    c: &Case,
    hidden: u64,
    inter: u64,
    precision: ActivationPrecision,
    skew: u64,
) -> Vec<u8> {
    let mut upload = |bytes: &[u8], skew: u64| -> Upload<M> {
        let padded = [vec![0xA5; skew as usize], bytes.to_vec()].concat();
        let mut a = ok(memory.allocate_device_bytes(padded.len() as u64));
        ok(memory.populate_device_allocation_from_host(&mut a, 0, &padded));
        (a, skew)
    };
    let x = upload(&c.input, 0);
    let mut mats = Vec::new();
    for (gate_up, down) in &c.experts {
        let mut one = |m: &Matrix| {
            (
                upload(&m.codes, skew),
                upload(&m.scales, 0),
                upload(&m.tensor_scale, 0),
                (m.codes.len() as u64, m.scales.len() as u64),
            )
        };
        mats.push((one(gate_up), one(down)));
    }
    let mut activation = ok(memory.allocate_device_bytes(c.experts.len() as u64 * inter * 4));
    let mut y = ok(memory.allocate_device_bytes(hidden * 4));
    ok(memory.wait());
    let result = {
        let experts: Vec<_> = mats
            .iter()
            .map(|(gate_up, down)| PackedExpertViews {
                gate_up: packed::<M>(gate_up),
                down: packed::<M>(down),
            })
            .collect();
        let xv = view::<M>(&x, hidden * 4);
        let av = ok(DeviceAllocationViewMut::new(
            &mut activation,
            0,
            c.experts.len() as u64 * inter * 4,
        ));
        let ov = ok(DeviceAllocationViewMut::new(&mut y, 0, hidden * 4));
        ok(memory.execute_packed_routed_experts(
            xv, &experts, &c.weights, hidden, inter, precision, av, ov,
        ));
        ok(memory.wait());
        ok(memory.read(&y, hidden * 4))
    };
    let mut all = vec![x.0, activation, y];
    for (gate_up, down) in mats {
        for m in [gate_up, down] {
            all.extend([m.0.0, m.1.0, m.2.0]);
        }
    }
    for mut a in all {
        ok(memory.release_device_allocation(&mut a));
    }
    result
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn fused_routed_experts_are_bit_equal_to_the_cpu_reference() {
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    let mut rocm = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    // The model shape, an odd small shape, and unaligned code views (odd and 8-aligned skews).
    let cases = [
        (7_u64, 2048_usize, 512_usize, 8_usize, 0_u64),
        (11, 48, 32, 3, 0),
        (13, 48, 32, 3, 1),
        (17, 2048, 512, 8, 3),
        (19, 2048, 512, 5, 8),
        (23, 16, 16, 1, 0),
        (29, 176, 112, 16, 5),
    ];
    for (seed, hidden, inter, count, skew) in cases {
        let c = case(seed, hidden, inter, count);
        for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
            let want = run(&mut cpu, &c, hidden as u64, inter as u64, precision, skew);
            let got = run(&mut rocm, &c, hidden as u64, inter as u64, precision, skew);
            assert_eq!(
                got, want,
                "H={hidden} I={inter} experts={count} skew={skew} {precision:?}"
            );
            assert!(
                want.chunks(4)
                    .any(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) != 0.0)
            );
        }
    }
}

/// Runs `tokens` tokens through one rows call; token `t` takes the experts
/// `picks[t]` of the shared pool, so tokens repeat experts as streams do.
/// Returns every token's activations, then every token's output.
fn run_rows<M: Readback>(
    memory: &mut M,
    pool: &[(Matrix, Matrix)],
    picks: &[Vec<usize>],
    seed: u64,
    hidden: u64,
    inter: u64,
    precision: ActivationPrecision,
) -> Vec<Vec<u8>> {
    let mut upload = |bytes: &[u8]| -> Upload<M> {
        let mut a = ok(memory.allocate_device_bytes(bytes.len() as u64));
        ok(memory.populate_device_allocation_from_host(&mut a, 0, bytes));
        (a, 0)
    };
    let tokens: Vec<_> = (0..picks.len())
        .map(|t| upload(&case(seed + t as u64, hidden as usize, 16, 1).input))
        .collect();
    let mats: Vec<_> = pool
        .iter()
        .map(|(gate_up, down)| {
            let mut one = |m: &Matrix| {
                (
                    upload(&m.codes),
                    upload(&m.scales),
                    upload(&m.tensor_scale),
                    (m.codes.len() as u64, m.scales.len() as u64),
                )
            };
            (one(gate_up), one(down))
        })
        .collect();
    let mut rng = Rng(seed ^ 0x9E37_79B9);
    let weights: Vec<f32> = picks
        .iter()
        .flatten()
        .map(|_| f32::from_bits(((rng.next() % 1000) as f32 / 1000.0).to_bits() & 0xFFFF_0000))
        .collect();
    let counts: Vec<usize> = picks.iter().map(Vec::len).collect();
    let mut activations: Vec<_> = counts
        .iter()
        .map(|c| ok(memory.allocate_device_bytes(*c as u64 * inter * 4)))
        .collect();
    let mut ys: Vec<_> = picks
        .iter()
        .map(|_| ok(memory.allocate_device_bytes(hidden * 4)))
        .collect();
    ok(memory.wait());
    let mut result = Vec::new();
    {
        let experts: Vec<_> = picks
            .iter()
            .flatten()
            .map(|e| PackedExpertViews {
                gate_up: packed::<M>(&mats[*e].0),
                down: packed::<M>(&mats[*e].1),
            })
            .collect();
        let xv: Vec<_> = tokens.iter().map(|x| view::<M>(x, hidden * 4)).collect();
        let mut av: Vec<_> = activations
            .iter_mut()
            .zip(&counts)
            .map(|(a, c)| ok(DeviceAllocationViewMut::new(a, 0, *c as u64 * inter * 4)))
            .collect();
        let mut ov: Vec<_> = ys
            .iter_mut()
            .map(|y| ok(DeviceAllocationViewMut::new(y, 0, hidden * 4)))
            .collect();
        ok(memory.execute_packed_routed_experts_rows(
            &xv, &experts, &counts, &weights, hidden, inter, precision, &mut av, &mut ov,
        ));
        ok(memory.wait());
    }
    for (a, c) in activations.iter().zip(&counts) {
        result.push(ok(memory.read(a, *c as u64 * inter * 4)));
    }
    for y in &ys {
        result.push(ok(memory.read(y, hidden * 4)));
    }
    let mut all: Vec<_> = tokens.into_iter().map(|t| t.0).collect();
    all.extend(activations);
    all.extend(ys);
    for (gate_up, down) in mats {
        for m in [gate_up, down] {
            all.extend([m.0.0, m.1.0, m.2.0]);
        }
    }
    for mut a in all {
        ok(memory.release_device_allocation(&mut a));
    }
    result
}

/// Several tokens per launch, whose slots read shared experts: the rows
/// kernels group the slots of a launch by token and expert, so tokens that
/// pick the same experts, in the same or another order, must still give the
/// bits of one call per token.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn fused_routed_expert_rows_with_shared_experts_are_bit_equal_to_the_cpu_reference() {
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    let mut rocm = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    // The model shape (wide gate-up and down kernels) and a smaller wide shape.
    for (seed, hidden, inter) in [(31_u64, 2048_usize, 512_usize), (37, 1024, 512)] {
        let pool = case(seed, hidden, inter, 10).experts;
        let mut rng = Rng(seed + 1);
        for tokens in [2_usize, 3, 5, 8, 16] {
            // Eight distinct experts per token from a pool of ten, so most
            // experts are shared by many tokens; the last token takes fewer.
            let picks: Vec<Vec<usize>> = (0..tokens)
                .map(|t| {
                    let mut ids: Vec<usize> = (0..10).collect();
                    for i in (1..ids.len()).rev() {
                        ids.swap(i, rng.next() as usize % (i + 1));
                    }
                    ids.truncate(if t + 1 == tokens { 3 } else { 8 });
                    ids
                })
                .collect();
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let (h, i) = (hidden as u64, inter as u64);
                let want = run_rows(&mut cpu, &pool, &picks, seed, h, i, precision);
                let got = run_rows(&mut rocm, &pool, &picks, seed, h, i, precision);
                for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        g == w,
                        "H={hidden} I={inter} tokens={tokens} [{k}] {precision:?}"
                    );
                }
                assert!(
                    want.last()
                        .unwrap_or(&Vec::new())
                        .chunks(4)
                        .any(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) != 0.0)
                );
            }
        }
    }
}
