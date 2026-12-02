use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_oracle::config::NumericsMode;
use atlas_oracle::ops::{bf, dot_blocked};

fn oracle(
    head_dim: usize,
    mode: NumericsMode,
    query: &[f32],
    weights: &[f32],
    rows: &[f32],
) -> Vec<f32> {
    rows.chunks_exact(head_dim)
        .map(|row| {
            let mut total = 0.0_f32;
            for (head, q) in query.chunks_exact(head_dim).enumerate() {
                let dot = bf(mode, dot_blocked(q, row));
                total += bf(mode, dot.max(0.0) * weights[head]);
            }
            bf(mode, total)
        })
        .collect()
}

fn mode_of(numerics: IndexerNumerics) -> NumericsMode {
    match numerics {
        IndexerNumerics::F32 => NumericsMode::F32,
        IndexerNumerics::UpstreamQat => NumericsMode::UpstreamQat,
    }
}

fn run(
    b: &mut ReferenceDeviceMemory,
    shape: (u64, u64, u64),
    numerics: IndexerNumerics,
    inputs: (&[f32], &[f32], &[f32]),
) -> Result<Vec<f32>, BackendError> {
    let g = IndexerScoreGeometry::new(shape.0, shape.1, shape.2, numerics)?;
    let q = allocation(b, &bytes(inputs.0));
    let w = allocation(b, &bytes(inputs.1));
    let r = allocation(b, &bytes(inputs.2));
    let mut y = allocation(b, &vec![0xaa; g.output_bytes() as usize]);
    b.execute_indexer_score(
        ok(DeviceAllocationView::new(&q, 0, g.query_bytes())),
        ok(DeviceAllocationView::new(&w, 0, g.weights_bytes())),
        ok(DeviceAllocationView::new(&r, 0, g.rows_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    )?;
    b.synchronize_indexer_score()?;
    Ok(floats(&ok(b.read_allocation_bytes(
        &y,
        0,
        g.output_bytes(),
    ))))
}

#[test]
fn scores_match_the_oracle_bit_for_bit() {
    for numerics in [IndexerNumerics::F32, IndexerNumerics::UpstreamQat] {
        for (heads, head_dim, rows) in [
            (2_u64, 128_u64, 7_u64),
            (3, 300, 129),
            (1, 5, 1),
            (4, 256, 40),
        ] {
            let q = data(1, (heads * head_dim) as usize);
            let w = data(2, heads as usize);
            let r = data(3, (rows * head_dim) as usize);
            let mut b = ReferenceDeviceMemory::new();
            let got = ok(run(&mut b, (heads, head_dim, rows), numerics, (&q, &w, &r)));
            assert_bits(
                &got,
                &oracle(head_dim as usize, mode_of(numerics), &q, &w, &r),
                &format!("{numerics:?} {heads}x{head_dim} rows {rows}"),
            );
        }
    }
}

#[test]
fn ties_and_all_negative_dots_are_exact() {
    for numerics in [IndexerNumerics::F32, IndexerNumerics::UpstreamQat] {
        let (heads, head_dim, rows) = (2_u64, 128_u64, 6_u64);
        let q = vec![1.0_f32; (heads * head_dim) as usize];
        let w = vec![0.75_f32, 0.5];
        let mut r = vec![0.5_f32; (rows * head_dim) as usize];
        for row in [2_usize, 5] {
            r[row * 128..(row + 1) * 128].fill(-0.25);
        }
        for (i, v) in r[3 * 128..4 * 128].iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1.5 } else { -0.5 };
        }
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(&mut b, (heads, head_dim, rows), numerics, (&q, &w, &r)));
        let expected = oracle(head_dim as usize, mode_of(numerics), &q, &w, &r);
        assert_bits(&got, &expected, &format!("{numerics:?}"));
        assert_eq!(got[0].to_bits(), got[1].to_bits());
        assert_eq!(got[0].to_bits(), got[4].to_bits());
        assert_eq!(got[2].to_bits(), 0.0_f32.to_bits());
        assert_eq!(got[5].to_bits(), 0.0_f32.to_bits());
        assert!(got[0] > 0.0 && got[3] > 0.0);
    }
}

#[test]
fn bf16_rounding_points_distinguish_the_modes() {
    // A value that is not BF16-representable survives in F32 mode and is
    // rounded in QAT mode, so the two modes cannot be mixed up.
    let q = vec![1.0_f32];
    let w = vec![1.0_f32];
    let r = vec![1.000_976_6_f32];
    let mut b = ReferenceDeviceMemory::new();
    let plain = ok(run(&mut b, (1, 1, 1), IndexerNumerics::F32, (&q, &w, &r)));
    let qat = ok(run(
        &mut b,
        (1, 1, 1),
        IndexerNumerics::UpstreamQat,
        (&q, &w, &r),
    ));
    assert_eq!(plain[0].to_bits(), 1.000_976_6_f32.to_bits());
    assert_eq!(qat[0].to_bits(), 1.0_f32.to_bits());
}

#[test]
fn geometry_refuses_zero_and_overflow() {
    for (heads, head_dim, rows) in [
        (0, 8, 4),
        (2, 0, 4),
        (2, 8, 0),
        (u64::MAX, 2, 1),
        (2, u64::MAX, 1),
        (1 << 62, 1, 1),
        (1, 1 << 62, 1),
        (1, 8, 1 << 62),
    ] {
        assert!(
            IndexerScoreGeometry::new(heads, head_dim, rows, IndexerNumerics::F32).is_err(),
            "{heads} {head_dim} {rows}"
        );
    }
    let g = ok(IndexerScoreGeometry::new(2, 8, 5, IndexerNumerics::F32));
    assert_eq!(
        (
            g.query_bytes(),
            g.weights_bytes(),
            g.rows_bytes(),
            g.output_bytes()
        ),
        (64, 8, 160, 20)
    );
}

#[test]
fn every_wrong_length_misaligned_or_foreign_operand_is_refused_before_writing() {
    let g = ok(IndexerScoreGeometry::new(2, 4, 3, IndexerNumerics::F32));
    let sizes = [
        g.query_bytes(),
        g.weights_bytes(),
        g.rows_bytes(),
        g.output_bytes(),
    ];
    let mut count = 0;
    for operand in 0..4 {
        for (offset, delta) in [(0_u64, 4_i64), (0, -4), (1, 0), (2, 0)] {
            let mut b = ReferenceDeviceMemory::new();
            let mut buffers: Vec<ReferenceAllocation> = sizes
                .iter()
                .map(|s| allocation(&mut b, &vec![0xaa; *s as usize + 16]))
                .collect();
            let mut y = buffers.remove(3);
            let length = |i: usize| {
                if i == operand {
                    u64::try_from(i64::try_from(sizes[i]).unwrap_or(0) + delta).unwrap_or(0)
                } else {
                    sizes[i]
                }
            };
            let at = |i: usize| if i == operand { offset } else { 0 };
            let result = b.execute_indexer_score(
                ok(DeviceAllocationView::new(&buffers[0], at(0), length(0))),
                ok(DeviceAllocationView::new(&buffers[1], at(1), length(1))),
                ok(DeviceAllocationView::new(&buffers[2], at(2), length(2))),
                g,
                ok(DeviceAllocationViewMut::new(&mut y, at(3), length(3))),
            );
            assert!(
                result.is_err(),
                "operand {operand} offset {offset} delta {delta}"
            );
            assert_eq!(
                ok(b.read_allocation_bytes(&y, 0, sizes[3] + 16)),
                vec![0xaa; sizes[3] as usize + 16],
                "operand {operand}"
            );
            count += 1;
        }
    }
    assert_eq!(count, 16);
    for foreign in 0..4 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 4096);
        let mut buffers: Vec<ReferenceAllocation> = (0..4)
            .map(|i| {
                let size = vec![0xaa; sizes[i] as usize];
                if i == foreign {
                    allocation(&mut other, &size)
                } else {
                    allocation(&mut b, &size)
                }
            })
            .collect();
        let mut y = buffers.remove(3);
        let result = b.execute_indexer_score(
            ok(DeviceAllocationView::new(&buffers[0], 0, sizes[0])),
            ok(DeviceAllocationView::new(&buffers[1], 0, sizes[1])),
            ok(DeviceAllocationView::new(&buffers[2], 0, sizes[2])),
            g,
            ok(DeviceAllocationViewMut::new(&mut y, 0, sizes[3])),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {foreign}"
        );
    }
}

#[test]
fn injected_execute_and_synchronize_faults_surface_and_the_next_call_succeeds() {
    for operation in [
        NumericalExecutionOperation::Execute,
        NumericalExecutionOperation::Synchronize,
    ] {
        let mut b = ReferenceDeviceMemory::with_fault_plan(
            ReferenceFaultPlan::new().fail_numerical_on_call(
                NumericalPrimitive::IndexerScore,
                operation,
                1,
            ),
        );
        let (q, w, r) = (data(1, 8), data(2, 2), data(3, 12));
        assert!(
            run(&mut b, (2, 4, 3), IndexerNumerics::F32, (&q, &w, &r)).is_err(),
            "{operation:?}"
        );
        let next = ok(run(&mut b, (2, 4, 3), IndexerNumerics::F32, (&q, &w, &r)));
        assert_bits(
            &next,
            &oracle(4, NumericsMode::F32, &q, &w, &r),
            "after fault",
        );
    }
}
