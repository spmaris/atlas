//! The 4-bit expert product on ROCm against the CPU reference: bit-equal for
//! random codes, E4M3 scales (including subnormals and both signs), tensor
//! scales and BF16-representable inputs.

use atlas_backend::{
    BackendError, BlockScaledE2m1LinearBackend, DeviceAllocation, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceDiscovery, DeviceId, DeviceSelection, select_device,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
use atlas_core::ActivationPrecision;
use atlas_testkit::ok;

/// Test-only readback, an inherent method on each backend.
trait Readback: BlockScaledE2m1LinearBackend {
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

struct Case {
    input: Vec<u8>,
    codes: Vec<u8>,
    scales: Vec<u8>,
    tensor_scale: Vec<u8>,
}

fn case(seed: u64, cols: usize, rows: usize) -> Case {
    let mut rng = Rng(seed);
    let input = (0..cols)
        .flat_map(|_| {
            // BF16-representable values in about [-4, 4].
            let value = (rng.next() % 4097) as f32 / 512.0 - 4.0;
            f32::from_bits(value.to_bits() & 0xFFFF_0000).to_le_bytes()
        })
        .collect();
    let codes = (0..rows * cols / 2).map(|_| rng.next() as u8).collect();
    let scales = (0..rows * cols / 16)
        .map(|_| {
            // Exponent field 0 (subnormal) to 10, never the NaN encoding.
            let exponent = (rng.next() % 11) as u8;
            let sign = ((rng.next() & 1) as u8) << 7;
            sign | (exponent << 3) | (rng.next() % 8) as u8
        })
        .collect();
    let tensor_scale = (0.001 + (rng.next() % 1000) as f32 / 1000.0)
        .to_le_bytes()
        .to_vec();
    Case {
        input,
        codes,
        scales,
        tensor_scale,
    }
}

fn view<A: DeviceAllocation>(a: &A) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn run<M: Readback>(
    memory: &mut M,
    c: &Case,
    cols: u64,
    rows: u64,
    precision: ActivationPrecision,
    code_offset: u64,
) -> Vec<u8> {
    let mut upload = |bytes: &[u8]| {
        let mut a = ok(memory.allocate_device_bytes(bytes.len() as u64));
        ok(memory.populate_device_allocation_from_host(&mut a, 0, bytes));
        a
    };
    let (x, codes, scales, ts) = (
        upload(&c.input),
        upload(&[vec![0xA5; code_offset as usize], c.codes.clone()].concat()),
        upload(&c.scales),
        upload(&c.tensor_scale),
    );
    let mut y = ok(memory.allocate_device_bytes(rows * 4));
    ok(memory.wait());
    let out = ok(DeviceAllocationViewMut::new(&mut y, 0, rows * 4));
    ok(memory.execute_block_scaled_e2m1_linear(
        view(&x),
        ok(DeviceAllocationView::new(
            &codes,
            code_offset,
            c.codes.len() as u64,
        )),
        view(&scales),
        view(&ts),
        cols,
        rows,
        precision,
        out,
    ));
    ok(memory.wait());
    let result = ok(memory.read(&y, rows * 4));
    for mut a in [x, codes, scales, ts, y] {
        ok(memory.release_device_allocation(&mut a));
    }
    result
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn block_scaled_e2m1_linear_is_bit_equal_to_the_cpu_reference() {
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, 0)),
    ));
    let mut rocm = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::new();
    // The large shapes, then tails: a lone block, a partial octet, many rows per group, and code
    // views at odd and 8-aligned offsets that force the byte-load path.
    let cases = [
        (7_u64, 2048_usize, 1024_usize, 0_u64),
        (11, 512, 2048, 0),
        (13, 16, 3, 0),
        (17, 48, 257, 0),
        (19, 144, 1000, 0),
        (23, 2064, 70, 0),
        (29, 2064, 70, 8),
        (31, 2048, 33, 1),
        (37, 160, 129, 3),
        (41, 1040, 65, 8),
    ];
    for (seed, cols, rows, code_offset) in cases {
        let c = case(seed, cols, rows);
        for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
            let want = run(
                &mut cpu,
                &c,
                cols as u64,
                rows as u64,
                precision,
                code_offset,
            );
            let got = run(
                &mut rocm,
                &c,
                cols as u64,
                rows as u64,
                precision,
                code_offset,
            );
            assert_eq!(
                got, want,
                "K={cols} N={rows} offset={code_offset} {precision:?}"
            );
            assert!(
                want.chunks(4)
                    .any(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) != 0.0)
            );
        }
    }
}
