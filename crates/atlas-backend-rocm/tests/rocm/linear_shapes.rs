use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

/// Byte offset placed in front of every operand of the unaligned variant. Four keeps the F32 and
/// BF16 alignment the views require but breaks the 16-byte alignment of the vector paths.
const UNALIGNED: u64 = 4;

fn open_rocm() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn lcg(seed: u64, count: u64) -> Vec<u32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as u32
        })
        .collect()
}

/// F32 values in [-scale, scale] with many distinct mantissas, so a changed order rounds differently.
fn values(seed: u64, count: u64, scale: f32) -> Vec<f32> {
    lcg(seed, count)
        .into_iter()
        .map(|v| ((v % 200_001) as f32 - 100_000.) / 100_000. * scale)
        .collect()
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn upload<B: DeviceMemoryBackend>(b: &mut B, offset: u64, bytes: &[u8]) -> B::Allocation {
    let mut allocation = ok(b.allocate_device_bytes(offset + bytes.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut allocation, offset, bytes));
    allocation
}

fn read_back<B: BoundedF32ReadbackBackend>(
    b: &mut B,
    output: &B::Allocation,
    offset: u64,
    rows: u64,
) -> Vec<u32> {
    let mut values = vec![0_f32; rows as usize];
    ok(b.read_f32_slice(
        ok(DeviceAllocationView::new(output, offset, rows * 4)),
        &mut values,
    ));
    ok(b.synchronize_f32_readback());
    values.iter().map(|v| v.to_bits()).collect()
}

struct Operands {
    x: Vec<u8>,
    activation: Option<Vec<u8>>,
    weights: Vec<u8>,
    scales: Vec<u8>,
}

enum Kind {
    Linear(StoredDType),
    Fp8,
    F4 { activation_block: u64 },
}

fn run<B>(b: &mut B, kind: &Kind, columns: u64, rows: u64, o: &Operands, offset: u64) -> Vec<u32>
where
    B: LinearExecutionBackend
        + BlockScaledFp8LinearBackend
        + PackedF4ExecutionBackend
        + BoundedF32ReadbackBackend,
{
    let mut x = upload(b, offset, &o.x);
    let mut a = upload(b, offset, o.activation.as_deref().unwrap_or(&[0; 4]));
    let mut w = upload(b, offset, &o.weights);
    let mut s = upload(
        b,
        offset,
        if o.scales.is_empty() {
            &[0; 4]
        } else {
            &o.scales
        },
    );
    let mut y = ok(b.allocate_device_bytes(offset + rows * 4));
    ok(b.synchronize_device_transfers());
    let xv = ok(DeviceAllocationView::new(&x, offset, o.x.len() as u64));
    let wv = ok(DeviceAllocationView::new(
        &w,
        offset,
        o.weights.len() as u64,
    ));
    let sv = ok(DeviceAllocationView::new(
        &s,
        offset,
        o.scales.len().max(1) as u64,
    ));
    let yv = ok(DeviceAllocationViewMut::new(&mut y, offset, rows * 4));
    match (kind, &o.activation) {
        (Kind::Linear(dtype), _) => {
            ok(b.execute_linear_to_f32(xv, wv, columns, rows, *dtype, yv));
            ok(b.synchronize_linear_execution());
        }
        (Kind::Fp8, None) => {
            let g = ok(BlockScaledFp8Geometry::new(columns, rows));
            ok(b.execute_block_scaled_fp8_linear_to_f32(xv, wv, sv, g, yv));
            ok(b.synchronize_block_scaled_fp8_linear());
        }
        (Kind::Fp8, Some(activation)) => {
            let g = ok(BlockScaledFp8Geometry::new(columns, rows));
            let av = ok(DeviceAllocationView::new(
                &a,
                offset,
                activation.len() as u64,
            ));
            ok(
                b.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                    xv, av, wv, sv, g, yv,
                ),
            );
            ok(b.synchronize_block_scaled_fp8_linear());
        }
        (Kind::F4 { .. }, None) => {
            let g = ok(PackedF4Geometry::new(columns, rows));
            ok(b.execute_packed_f4_to_f32(xv, wv, sv, g, yv));
            ok(b.synchronize_packed_f4());
        }
        (Kind::F4 { activation_block }, Some(activation)) => {
            let g = ok(PackedF4Geometry::new(columns, rows));
            let av = ok(DeviceAllocationView::new(
                &a,
                offset,
                activation.len() as u64,
            ));
            ok(b.execute_packed_f4_with_activation_scales_to_f32(
                xv,
                av,
                *activation_block,
                wv,
                sv,
                g,
                yv,
            ));
            ok(b.synchronize_packed_f4());
        }
    }
    let result = read_back(b, &y, offset, rows);
    for allocation in [&mut x, &mut a, &mut w, &mut s, &mut y] {
        ok(b.release_device_allocation(allocation));
    }
    result
}

fn check(
    gpu: &mut RocmDeviceMemory,
    kind: &Kind,
    label: &str,
    columns: u64,
    rows: u64,
    o: &Operands,
) {
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 30);
    let expected = run(&mut cpu, kind, columns, rows, o, 0);
    for offset in [0, UNALIGNED] {
        let actual = run(gpu, kind, columns, rows, o, offset);
        let mismatches = actual.iter().zip(&expected).filter(|(a, e)| a != e).count();
        println!(
            "{label} columns={columns} rows={rows} scaled={} offset={offset} bit_mismatches={mismatches}",
            o.activation.is_some()
        );
        assert_eq!(
            actual, expected,
            "{label} columns={columns} rows={rows} offset={offset}"
        );
    }
}

/// Activation scales: powers of two and non-powers, so the scale product order matters.
fn activation_scales(seed: u64, count: u64) -> Vec<u8> {
    f32_bytes(
        &lcg(seed, count)
            .into_iter()
            .map(|v| (1.0 + (v % 1000) as f32 / 997.0) * 2_f32.powi((v % 7) as i32 - 3))
            .collect::<Vec<_>>(),
    )
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_linear_kernels_match_cpu_bit_for_bit_across_work_layouts() {
    let mut gpu = open_rocm();
    let linear_shapes = [
        (128_u64, 3_u64),
        (130, 5),
        (1, 7),
        (4096, 1),
        (1024, 37),
        (4096, 257),
        (32_896, 3),
        (33_000, 2),
    ];
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        for (columns, rows) in linear_shapes {
            let w = values(columns ^ rows, columns * rows, 0.25);
            let weights = if dtype == StoredDType::F32 {
                f32_bytes(&w)
            } else {
                w.iter()
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect()
            };
            let o = Operands {
                x: f32_bytes(&values(columns, columns, 4.)),
                activation: None,
                weights,
                scales: Vec::new(),
            };
            check(
                &mut gpu,
                &Kind::Linear(dtype),
                &format!("linear {dtype:?}"),
                columns,
                rows,
                &o,
            );
        }
    }
    let fp8_shapes = [
        (128_u64, 3_u64),
        (130, 5),
        (1, 7),
        (4096, 1),
        (1024, 37),
        (4096, 300),
        (32_896, 3),
        (33_000, 2),
    ];
    for scaled in [false, true] {
        for (columns, rows) in fp8_shapes {
            let g = ok(BlockScaledFp8Geometry::new(columns, rows));
            // Every E4M3 code except the two NaN codes (0x7f, 0xff), subnormals included.
            let weights = lcg(columns + rows, g.weight_bytes())
                .into_iter()
                .map(|v| {
                    let code = v as u8;
                    if code & 0x7f == 0x7f { code ^ 1 } else { code }
                })
                .collect();
            let scales = lcg(rows, g.scale_bytes())
                .into_iter()
                .map(|v| 120 + (v % 15) as u8)
                .collect();
            let o = Operands {
                x: f32_bytes(&values(columns * 3, columns, 4.)),
                activation: scaled.then(|| activation_scales(columns, g.scale_columns())),
                weights,
                scales,
            };
            check(&mut gpu, &Kind::Fp8, "fp8", columns, rows, &o);
        }
    }
    // Packed F4: 32-column blocks, so 257 blocks is 8224 columns. Columns must be even.
    let f4_shapes = [
        (32_u64, 3_u64),
        (34, 5),
        (2, 7),
        (4096, 1),
        (2048, 37),
        (64, 300),
        (8224, 3),
        (8226, 2),
    ];
    for activation_block in [0_u64, 32, 128] {
        for (columns, rows) in f4_shapes {
            if activation_block != 0 && columns % activation_block != 0 {
                continue;
            }
            let g = ok(PackedF4Geometry::new(columns, rows));
            let o = Operands {
                x: f32_bytes(&values(columns * 5, columns, 4.)),
                activation: (activation_block != 0)
                    .then(|| activation_scales(columns + 1, columns / activation_block)),
                weights: lcg(columns * rows, g.weight_bytes())
                    .into_iter()
                    .map(|v| v as u8)
                    .collect(),
                scales: lcg(rows + 3, g.scale_bytes())
                    .into_iter()
                    .map(|v| 120 + (v % 15) as u8)
                    .collect(),
            };
            check(
                &mut gpu,
                &Kind::F4 { activation_block },
                "f4",
                columns,
                rows,
                &o,
            );
        }
    }
}
