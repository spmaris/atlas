use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn values(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 250.0 - 4.0
        })
        .collect()
}

fn gpu() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn upload<B: DeviceMemoryBackend>(b: &mut B, data: &[u8]) -> B::Allocation {
    let mut a = ok(b.allocate_device_bytes(data.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, data));
    ok(b.synchronize_device_transfers());
    a
}

trait Readable: DeviceMemoryBackend {
    fn read_bytes(&self, a: &Self::Allocation, length: u64) -> Vec<u8>;
}

impl Readable for ReferenceDeviceMemory {
    fn read_bytes(&self, a: &ReferenceAllocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}

impl Readable for RocmDeviceMemory {
    fn read_bytes(&self, a: &RocmAllocation, length: u64) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, length))
    }
}

fn read<B: Readable>(b: &B, a: &B::Allocation, length: u64) -> Vec<u8> {
    b.read_bytes(a, length)
}

fn pool<B: OverlappedCompressorPoolExecutionBackend + Readable>(
    b: &mut B,
    head_dim: u64,
    dtype: StoredDType,
    has_previous: bool,
    seed: u32,
) -> Vec<f32> {
    let ratio = 4_u64;
    let n = (ratio * 2 * head_dim) as usize;
    let g = ok(OverlappedCompressorPoolGeometry::new(
        ratio, head_dim, dtype,
    ));
    let (pv, ps) = (values(seed, n), values(seed + 1, n));
    let (cv, mut cs) = (values(seed + 2, n), values(seed + 3, n));
    cs[n - 1] += 80.0;
    let ape = values(seed + 4, n);
    let previous = (upload(b, &bytes(&pv)), upload(b, &bytes(&ps)));
    let (va, sa) = (upload(b, &bytes(&cv)), upload(b, &bytes(&cs)));
    let ba = if dtype == StoredDType::Bf16 {
        upload(b, &bf16_bytes(&ape))
    } else {
        upload(b, &bytes(&ape))
    };
    let mut y = ok(b.allocate_device_bytes(g.output_bytes()));
    ok(b.execute_overlapped_compressor_pool(
        has_previous.then(|| PreviousPoolGroup {
            values: ok(DeviceAllocationView::new(&previous.0, 0, g.plane_bytes())),
            scores: ok(DeviceAllocationView::new(&previous.1, 0, g.plane_bytes())),
        }),
        ok(DeviceAllocationView::new(&va, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&sa, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&ba, 0, g.bias_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    ));
    ok(b.synchronize_overlapped_compressor_pool());
    floats(&read(b, &y, g.output_bytes()))
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_overlapped_compressor_pool_matches_cpu() {
    let mut gpu = gpu();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    let (mut compared, mut exact, mut worst) = (0_usize, 0_usize, 0.0_f32);
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        for has_previous in [false, true] {
            for head_dim in [3_u64, 8, 128, 512, 1000] {
                let expected = pool(&mut cpu, head_dim, dtype, has_previous, 1);
                let actual = pool(&mut gpu, head_dim, dtype, has_previous, 1);
                assert_eq!(actual.len(), expected.len());
                for (x, y) in actual.iter().zip(&expected) {
                    // `expf` is the only transcendental and may differ in its last
                    // bit; NaN fails because only a true `<=` passes.
                    assert!(
                        (x - y).abs() <= 1e-5 * (1.0 + y.abs()),
                        "{dtype:?} previous {has_previous} head_dim {head_dim}: {x} vs {y}"
                    );
                    worst = worst.max((x - y).abs() / (1.0 + y.abs()));
                    exact += usize::from(x.to_bits() == y.to_bits());
                    compared += 1;
                }
            }
        }
    }
    println!(
        "overlapped pool: {exact} of {compared} channels bit-identical, worst relative {worst:e}"
    );
    assert_eq!(compared, 4 * (3 + 8 + 128 + 512 + 1000));
}

fn hadamard<B: HadamardFp4ExecutionBackend + Readable>(
    b: &mut B,
    rows: u64,
    row_len: u64,
    numerics: IndexerNumerics,
    input: &[f32],
) -> Vec<f32> {
    let g = ok(HadamardFp4Geometry::new(rows, row_len, numerics));
    let mut a = upload(b, &bytes(input));
    ok(b.execute_hadamard_fp4(ok(DeviceAllocationViewMut::new(&mut a, 0, g.bytes())), g));
    ok(b.synchronize_hadamard_fp4());
    floats(&read(b, &a, g.bytes()))
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_hadamard_fp4_is_bit_exact_with_cpu() {
    let mut gpu = gpu();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    let mut compared = 0_usize;
    for numerics in [IndexerNumerics::F32, IndexerNumerics::UpstreamQat] {
        for (rows, row_len) in [(1_u64, 32_u64), (3, 64), (2, 128), (5, 1024), (4, 32)] {
            let mut input = values(7, (rows * row_len) as usize);
            input[..32].fill(0.0);
            if rows > 1 {
                input[row_len as usize..row_len as usize + 32].fill(3.0e4);
            }
            input[(rows * row_len) as usize - 32..].fill(0.0);
            input[(rows * row_len) as usize - 32] = 2.5 * 32.0_f32.sqrt();
            let expected = hadamard(&mut cpu, rows, row_len, numerics, &input);
            let actual = hadamard(&mut gpu, rows, row_len, numerics, &input);
            for (i, (x, y)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{numerics:?} {rows}x{row_len} element {i}: {x} vs {y}"
                );
                compared += 1;
            }
        }
    }
    for row_len in [1_u64, 2, 4, 8, 16] {
        let input = values(9, row_len as usize * 3);
        let expected = hadamard(&mut cpu, 3, row_len, IndexerNumerics::F32, &input);
        let actual = hadamard(&mut gpu, 3, row_len, IndexerNumerics::F32, &input);
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "row_len {row_len}"
        );
        compared += actual.len();
    }
    println!("hadamard fp4: {compared} elements bit-identical");
}

fn score<B: IndexerScoreExecutionBackend + Readable>(
    b: &mut B,
    shape: (u64, u64, u64),
    numerics: IndexerNumerics,
    inputs: (&[f32], &[f32], &[f32]),
) -> Vec<f32> {
    let g = ok(IndexerScoreGeometry::new(
        shape.0, shape.1, shape.2, numerics,
    ));
    let q = upload(b, &bytes(inputs.0));
    let w = upload(b, &bytes(inputs.1));
    let r = upload(b, &bytes(inputs.2));
    let mut y = ok(b.allocate_device_bytes(g.output_bytes()));
    ok(b.execute_indexer_score(
        ok(DeviceAllocationView::new(&q, 0, g.query_bytes())),
        ok(DeviceAllocationView::new(&w, 0, g.weights_bytes())),
        ok(DeviceAllocationView::new(&r, 0, g.rows_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    ));
    ok(b.synchronize_indexer_score());
    floats(&read(b, &y, g.output_bytes()))
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_indexer_score_is_bit_exact_with_cpu() {
    let mut gpu = gpu();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 26);
    let mut compared = 0_usize;
    for numerics in [IndexerNumerics::F32, IndexerNumerics::UpstreamQat] {
        // 64 heads is the real model's count and exercises the 64-thread chunking;
        // 70 heads needs a second chunk; 300 head_dim spans three 128-blocks.
        for (heads, head_dim, rows) in [
            (2_u64, 128_u64, 7_u64),
            (3, 300, 129),
            (1, 5, 1),
            (64, 128, 40),
            (70, 128, 9),
            (4, 256, 600),
        ] {
            let q = values(1, (heads * head_dim) as usize);
            let w = values(2, heads as usize);
            let mut r = values(3, (rows * head_dim) as usize);
            if rows > 4 {
                let d = head_dim as usize;
                let first = r[..d].to_vec();
                r[d..2 * d].copy_from_slice(&first);
                for (dst, src) in r[2 * d..3 * d].iter_mut().zip(&q[..d]) {
                    *dst = -src.abs() - 0.25;
                }
            }
            let shape = (heads, head_dim, rows);
            let expected = score(&mut cpu, shape, numerics, (&q, &w, &r));
            let actual = score(&mut gpu, shape, numerics, (&q, &w, &r));
            for (i, (x, y)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "{numerics:?} {shape:?} row {i}: {x} vs {y}"
                );
                compared += 1;
            }
        }
    }
    println!("indexer score: {compared} scores bit-identical");
}

fn gather<B: RowGatherExecutionBackend + Readable>(
    b: &mut B,
    data: &[u8],
    rows: u64,
    row_bytes: u64,
    indices: &[u32],
    source_offset: u64,
    row_offset: u64,
) -> Vec<u8> {
    let count = indices.len() as u64;
    let g = ok(RowGatherGeometry::new(row_bytes, rows, count));
    let mut padded = vec![0x55_u8; source_offset as usize];
    padded.extend_from_slice(data);
    let source = upload(b, &padded);
    let total = (row_offset + count + 2) * row_bytes;
    let mut destination = upload(b, &vec![0xaa; total as usize]);
    ok(b.execute_row_gather(
        ok(DeviceAllocationView::new(
            &source,
            source_offset,
            g.source_bytes(),
        )),
        indices,
        g,
        ok(DeviceAllocationViewMut::new(
            &mut destination,
            row_offset * row_bytes,
            g.destination_bytes(),
        )),
    ));
    ok(b.synchronize_row_gather());
    read(b, &destination, total)
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_row_gather_is_bit_exact_with_cpu_and_refuses_before_writing() {
    let mut gpu = gpu();
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(1 << 26);
    let mut compared = 0_usize;
    // (rows, row_bytes, indices, source offset, destination row offset): word-wide
    // and byte-wide paths (130 and 1 byte rows, odd source offset), repeats, a
    // reversal and the 512 row limit.
    let cases: Vec<(u64, u64, Vec<u32>, u64, u64)> = vec![
        (8, 4, vec![7, 0, 0, 3, 7, 1], 0, 3),
        (3, 1, vec![2, 1, 0], 0, 0),
        (5, 130, vec![4], 1, 2),
        (600, 16, (0..512_u32).map(|i| 599 - i).collect(), 0, 1),
        (2, 8, (0..512_u32).map(|i| i % 2).collect(), 4, 0),
        (4, 1024, vec![3, 3, 2, 1, 0], 0, 0),
    ];
    for (rows, row_bytes, indices, source_offset, row_offset) in cases {
        let data: Vec<u8> = (0..rows * row_bytes)
            .map(|i| {
                (i as u8)
                    .wrapping_mul(31)
                    .wrapping_add((i / row_bytes) as u8)
            })
            .collect();
        let expected = gather(
            &mut cpu,
            &data,
            rows,
            row_bytes,
            &indices,
            source_offset,
            row_offset,
        );
        let actual = gather(
            &mut gpu,
            &data,
            rows,
            row_bytes,
            &indices,
            source_offset,
            row_offset,
        );
        assert_eq!(
            actual,
            expected,
            "{rows} rows of {row_bytes} bytes, {} indices",
            indices.len()
        );
        compared += actual.len();
    }
    let g = ok(RowGatherGeometry::new(4, 5, 2));
    let source = upload(&mut gpu, &[1_u8; 20]);
    let mut destination = upload(&mut gpu, &[0xaa_u8; 8]);
    let result = gpu.execute_row_gather(
        ok(DeviceAllocationView::new(&source, 0, 20)),
        &[1, 5],
        g,
        ok(DeviceAllocationViewMut::new(&mut destination, 0, 8)),
    );
    assert!(matches!(
        result,
        Err(BackendError::RowGatherIndexOutOfRange {
            position: 1,
            index: 5,
            rows: 5
        })
    ));
    ok(gpu.synchronize_row_gather());
    assert_eq!(read(&gpu, &destination, 8), vec![0xaa; 8]);
    println!("row gather: {compared} bytes identical");
}
