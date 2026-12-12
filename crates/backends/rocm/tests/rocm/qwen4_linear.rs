use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

fn linear<B: Dev + SequentialLinearExecutionBackend>(
    b: &mut B,
    x: &[f32],
    w: &[u8],
    columns: u64,
    rows: u64,
    dtype: StoredDType,
    precision: ActivationPrecision,
) -> Vec<f32> {
    let i = upload(b, &f32_bytes(x));
    let wa = upload(b, w);
    let mut o = zeros(b, rows * 4);
    ok(b.execute_sequential_linear(
        view(&i, columns * 4),
        view(&wa, w.len() as u64),
        None,
        columns,
        rows,
        dtype,
        precision,
        view_mut(&mut o, rows * 4),
    ));
    read_f32(b, &o, rows as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_sequential_linear_is_bit_identical_to_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    // Row and column counts straddle the 128-row and 32-column tiles.
    for (columns, rows) in [
        (1_u64, 1_u64),
        (5, 3),
        (33, 129),
        (130, 70),
        (2048, 300),
        (300, 1000),
        (40, 70),
        (2056, 130),
    ] {
        let x = lcg(columns, columns as usize, 3.0);
        let w = lcg(rows + 7, (rows * columns) as usize, 1.0);
        for dtype in [StoredDType::F32, StoredDType::Bf16] {
            let bytes = if dtype == StoredDType::F32 {
                f32_bytes(&w)
            } else {
                bf16_bytes(&w)
            };
            for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
                let g = linear(&mut gpu, &x, &bytes, columns, rows, dtype, precision);
                let c = linear(&mut cpu, &x, &bytes, columns, rows, dtype, precision);
                let d = diff(
                    &format!("seq_linear {columns}x{rows} {dtype:?} {precision:?}"),
                    &g,
                    &c,
                );
                assert_eq!(d.exact, d.total);
            }
        }
    }
}

fn offset_rows<B: Dev + SequentialLinearExecutionBackend>(b: &mut B, bf16: bool) -> Vec<f32> {
    let (columns, rows, skip) = (70_u64, 40_u64, 9_u64);
    let w = lcg(5, ((rows + skip) * columns) as usize, 1.0);
    let bytes = if bf16 { bf16_bytes(&w) } else { f32_bytes(&w) };
    let element = if bf16 { 2 } else { 4 };
    let i = upload(b, &f32_bytes(&lcg(6, columns as usize, 2.0)));
    let wa = upload(b, &bytes);
    let mut o = zeros(b, rows * 4);
    ok(b.execute_sequential_linear(
        view(&i, columns * 4),
        view_at(&wa, skip * columns * element, rows * columns * element),
        None,
        columns,
        rows,
        if bf16 {
            StoredDType::Bf16
        } else {
            StoredDType::F32
        },
        ActivationPrecision::Bf16,
        view_mut(&mut o, rows * 4),
    ));
    read_f32(b, &o, rows as usize)
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_sequential_linear_honours_a_row_range_weight_view() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for bf16 in [false, true] {
        let d = diff(
            "offset rows",
            &offset_rows(&mut gpu, bf16),
            &offset_rows(&mut cpu, bf16),
        );
        assert_eq!(d.exact, d.total);
    }
}

fn elementwise<B: Dev + RoundedElementwiseExecutionBackend>(
    b: &mut B,
    precision: ActivationPrecision,
    n: usize,
) -> [Vec<f32>; 4] {
    let bytes = n as u64 * 4;
    let a = upload(b, &f32_bytes(&lcg(1, n, 8.0)));
    let c = upload(b, &f32_bytes(&lcg(2, n, 8.0)));
    let logit = upload(b, &f32_bytes(&[0.75]));
    let mut glu = zeros(b, bytes);
    ok(b.execute_rounded_glu(
        view(&a, bytes),
        view(&c, bytes),
        n as u64,
        precision,
        view_mut(&mut glu, bytes),
    ));
    let mut add = zeros(b, bytes);
    ok(b.execute_rounded_add(
        view(&a, bytes),
        view(&c, bytes),
        n as u64,
        precision,
        view_mut(&mut add, bytes),
    ));
    let mut acc = upload(b, &f32_bytes(&lcg(3, n, 2.0)));
    ok(b.execute_rounded_weighted_accumulate(
        view(&a, bytes),
        0.3125,
        n as u64,
        precision,
        view_mut(&mut acc, bytes),
    ));
    let mut gated = zeros(b, bytes);
    ok(b.execute_rounded_gated_add(
        view(&a, bytes),
        view(&c, bytes),
        view(&logit, 4),
        n as u64,
        precision,
        view_mut(&mut gated, bytes),
    ));
    [
        read_f32(b, &glu, n),
        read_f32(b, &add, n),
        read_f32(b, &acc, n),
        read_f32(b, &gated, n),
    ]
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_rounded_elementwise_matches_the_cpu_reference() {
    let mut gpu = open_gpu();
    let mut cpu = open_cpu();
    for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
        for n in [1_usize, 7, 2048, 100_003] {
            let g = elementwise(&mut gpu, precision, n);
            let c = elementwise(&mut cpu, precision, n);
            for (index, name) in ["glu", "add", "weighted_accumulate", "gated_add"]
                .iter()
                .enumerate()
            {
                let d = diff(&format!("{name} {n} {precision:?}"), &g[index], &c[index]);
                // Only the exponential inside silu and sigmoid may differ, by one ulp.
                if *name == "add" || *name == "weighted_accumulate" {
                    assert_eq!(d.exact, d.total);
                } else {
                    assert!(
                        d.max_ulp <= 1 << 16
                            || precision == ActivationPrecision::F32 && d.max_ulp <= 2
                    );
                }
            }
        }
    }
}
