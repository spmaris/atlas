use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_oracle::config::NumericsMode;
use atlas_oracle::rotate_quant::{fake_quant_fp4, hadamard_rotate};

fn oracle(row: &[f32], numerics: IndexerNumerics) -> Vec<f32> {
    let mut x = row.to_vec();
    match numerics {
        IndexerNumerics::F32 => ok(hadamard_rotate(&mut x, NumericsMode::F32)),
        IndexerNumerics::UpstreamQat => {
            ok(hadamard_rotate(&mut x, NumericsMode::UpstreamQat));
            ok(fake_quant_fp4(&mut x));
        }
    }
    x
}

fn run(
    b: &mut ReferenceDeviceMemory,
    rows: u64,
    row_len: u64,
    numerics: IndexerNumerics,
    input: &[f32],
) -> Result<Vec<f32>, BackendError> {
    let g = HadamardFp4Geometry::new(rows, row_len, numerics)?;
    let mut a = allocation(b, &bytes(input));
    b.execute_hadamard_fp4(ok(DeviceAllocationViewMut::new(&mut a, 0, g.bytes())), g)?;
    b.synchronize_hadamard_fp4()?;
    Ok(floats(&ok(b.read_allocation_bytes(&a, 0, g.bytes()))))
}

#[test]
fn matches_the_oracle_rotation_and_fp4_quantization_bit_for_bit() {
    for numerics in [IndexerNumerics::F32, IndexerNumerics::UpstreamQat] {
        for (rows, row_len) in [(1_u64, 32_u64), (3, 64), (2, 128), (4, 1024), (2, 32)] {
            let mut input = data(1, (rows * row_len) as usize);
            input[..32].fill(0.0);
            if rows > 1 {
                input[(row_len as usize)..(row_len as usize) + 32].fill(3.0e4);
            }
            let mut b = ReferenceDeviceMemory::new();
            let got = ok(run(&mut b, rows, row_len, numerics, &input));
            let expected: Vec<f32> = input
                .chunks_exact(row_len as usize)
                .flat_map(|row| oracle(row, numerics))
                .collect();
            assert_bits(&got, &expected, &format!("{numerics:?} {rows}x{row_len}"));
        }
    }
}

#[test]
fn small_power_of_two_rows_are_exact_in_f32_mode_and_ties_round_to_even_codes() {
    for row_len in [1_u64, 2, 4, 8, 16] {
        let input = data(3, row_len as usize * 2);
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(&mut b, 2, row_len, IndexerNumerics::F32, &input));
        let expected: Vec<f32> = input
            .chunks_exact(row_len as usize)
            .flat_map(|row| oracle(row, IndexerNumerics::F32))
            .collect();
        assert_bits(&got, &expected, &format!("row_len {row_len}"));
    }
    // Midpoints between E2M1 codes (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 times
    // a power-of-two scale) must round to the even code under QAT. After the
    // butterfly of a row whose only nonzero value sits at index 0 every element
    // equals that value times 32^-0.5, so the quantizer sees one repeated value.
    for value in [0.25_f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0, 100.0] {
        let mut input = vec![0.0_f32; 32];
        input[0] = value * 32.0_f32.sqrt();
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(&mut b, 1, 32, IndexerNumerics::UpstreamQat, &input));
        assert_bits(
            &got,
            &oracle(&input, IndexerNumerics::UpstreamQat),
            &format!("tie {value}"),
        );
    }
}

#[test]
fn geometry_refuses_zero_non_power_of_two_long_rows_blocks_and_overflow() {
    let primitive = NumericalPrimitive::HadamardFp4;
    for (rows, row_len, numerics, reason) in [
        (
            0,
            32,
            IndexerNumerics::F32,
            NumericalGeometryFailure::ZeroDimension,
        ),
        (
            1,
            0,
            IndexerNumerics::F32,
            NumericalGeometryFailure::ZeroDimension,
        ),
        (
            1,
            48,
            IndexerNumerics::F32,
            NumericalGeometryFailure::PowerOfTwo,
        ),
        (
            1,
            2048,
            IndexerNumerics::F32,
            NumericalGeometryFailure::RowLimit,
        ),
        (
            1,
            16,
            IndexerNumerics::UpstreamQat,
            NumericalGeometryFailure::Block,
        ),
        (
            u64::MAX,
            32,
            IndexerNumerics::F32,
            NumericalGeometryFailure::Overflow,
        ),
        (
            1 << 62,
            32,
            IndexerNumerics::F32,
            NumericalGeometryFailure::Overflow,
        ),
        (
            1 << 62,
            1,
            IndexerNumerics::F32,
            NumericalGeometryFailure::Overflow,
        ),
    ] {
        assert!(
            matches!(
                HadamardFp4Geometry::new(rows, row_len, numerics),
                Err(BackendError::NumericalGeometry { primitive: p, reason: r }) if p == primitive && r == reason
            ),
            "{rows} {row_len} {numerics:?}"
        );
    }
    let g = ok(HadamardFp4Geometry::new(
        3,
        64,
        IndexerNumerics::UpstreamQat,
    ));
    assert_eq!((g.rows(), g.row_len(), g.bytes()), (3, 64, 768));
    assert_eq!(g.scale().to_bits(), 0.125_f32.to_bits());
}

#[test]
fn wrong_length_misaligned_and_foreign_spans_are_refused_without_a_write() {
    let g = ok(HadamardFp4Geometry::new(
        2,
        32,
        IndexerNumerics::UpstreamQat,
    ));
    for (offset, length) in [(0_u64, g.bytes() + 4), (0, g.bytes() - 4), (2, g.bytes())] {
        let mut b = ReferenceDeviceMemory::new();
        let mut a = allocation(&mut b, &vec![0xaa; g.bytes() as usize + 16]);
        let result =
            b.execute_hadamard_fp4(ok(DeviceAllocationViewMut::new(&mut a, offset, length)), g);
        assert!(result.is_err(), "{offset} {length}");
        assert_eq!(
            ok(b.read_allocation_bytes(&a, 0, g.bytes() + 16)),
            vec![0xaa; g.bytes() as usize + 16]
        );
    }
    let mut b = ReferenceDeviceMemory::new();
    let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 4096);
    let mut a = allocation(&mut other, &vec![0xaa; g.bytes() as usize]);
    let result = b.execute_hadamard_fp4(ok(DeviceAllocationViewMut::new(&mut a, 0, g.bytes())), g);
    assert!(matches!(
        result,
        Err(BackendError::AllocationDeviceMismatch { .. })
    ));
    assert_eq!(
        ok(other.read_allocation_bytes(&a, 0, g.bytes())),
        vec![0xaa; g.bytes() as usize]
    );
}

#[test]
fn injected_execute_and_synchronize_faults_surface_and_the_next_call_succeeds() {
    for operation in [
        NumericalExecutionOperation::Execute,
        NumericalExecutionOperation::Synchronize,
    ] {
        let mut b = ReferenceDeviceMemory::with_fault_plan(
            ReferenceFaultPlan::new().fail_numerical_on_call(
                NumericalPrimitive::HadamardFp4,
                operation,
                1,
            ),
        );
        let input = data(2, 32);
        assert!(
            run(&mut b, 1, 32, IndexerNumerics::UpstreamQat, &input).is_err(),
            "{operation:?}"
        );
        let next = ok(run(&mut b, 1, 32, IndexerNumerics::UpstreamQat, &input));
        assert_bits(
            &next,
            &oracle(&input, IndexerNumerics::UpstreamQat),
            "after fault",
        );
    }
}
