//! Calls of the expert row operations that a backend has to refuse, with the
//! error each one gives, before it writes anything.

use super::expert_rows::ExpertRowsBackend;
use super::quantization::{read, release, upload, view_of};
use crate::ok;
use atlas_backend::*;

const UNTOUCHED: u8 = 0xaa;

fn geometry_error(
    primitive: NumericalPrimitive,
    reason: NumericalGeometryFailure,
) -> Result<(), BackendError> {
    Err(BackendError::NumericalGeometry { primitive, reason })
}
fn span(operand: NumericalOperand, expected: u64, actual: u64) -> Result<(), BackendError> {
    Err(BackendError::NumericalSpan {
        operand,
        expected,
        actual,
    })
}
#[track_caller]
fn same(name: &str, actual: Result<(), BackendError>, expected: Result<(), BackendError>) {
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "{name}");
}

/// One product call: 64 columns, 3 output rows, a block of 4 input rows.
struct Call {
    rows: Vec<u32>,
    values: u64,
    activation: Option<(u64, u64)>,
    codes: u64,
    scales: u64,
    output: u64,
}
fn valid() -> Call {
    Call {
        rows: vec![3, 0],
        values: 1024,
        activation: Some((32, 32)),
        codes: 96,
        scales: 6,
        output: 24,
    }
}

pub fn products_are_refused<B: ExpertRowsBackend>(b: &mut B) {
    let source = upload(b, &[0; 8192]);
    let mut target = upload(b, &[UNTOUCHED; 8192]);
    let geometry = ok(PackedF4RowsGeometry::new(
        ok(PackedF4Geometry::new(64, 3)),
        4,
    ));
    let packed = NumericalPrimitive::PackedF4;
    let cases = [
        (
            "no row",
            Call {
                rows: vec![],
                ..valid()
            },
            geometry_error(packed, NumericalGeometryFailure::ZeroDimension),
        ),
        (
            "65 rows",
            Call {
                rows: vec![0; 65],
                output: 65 * 12,
                ..valid()
            },
            geometry_error(packed, NumericalGeometryFailure::RowLimit),
        ),
        (
            "row outside the block",
            Call {
                rows: vec![0, 4],
                ..valid()
            },
            Err(BackendError::ExpertRowOutOfRange { row: 4, rows: 4 }),
        ),
        (
            "values",
            Call {
                values: 1020,
                ..valid()
            },
            span(NumericalOperand::Input, 1024, 1020),
        ),
        (
            "codes",
            Call {
                codes: 95,
                ..valid()
            },
            span(NumericalOperand::Weights, 96, 95),
        ),
        (
            "weight scales",
            Call {
                scales: 7,
                ..valid()
            },
            span(NumericalOperand::Scales, 6, 7),
        ),
        (
            "activation scales of one row only",
            Call {
                activation: Some((32, 8)),
                ..valid()
            },
            span(NumericalOperand::ActivationScales, 32, 8),
        ),
        (
            "activation block",
            Call {
                activation: Some((48, 32)),
                ..valid()
            },
            Err(BackendError::PackedF4Geometry),
        ),
        (
            "output of one row",
            Call {
                output: 12,
                ..valid()
            },
            span(NumericalOperand::Output, 24, 12),
        ),
    ];
    for (name, call, expected) in cases {
        let input = PackedF4RowInput {
            values: view_of(&source, 0, call.values),
            activation: call.activation.map(|(block, length)| ActivationScaleRows {
                scales: view_of(&source, 0, length),
                block,
            }),
            rows: &call.rows,
        };
        let actual = b.execute_packed_f4_rows_to_f32(
            input,
            view_of(&source, 0, call.codes),
            view_of(&source, 0, call.scales),
            geometry,
            ok(DeviceAllocationViewMut::new(&mut target, 0, call.output)),
        );
        same(name, actual, expected);
    }
    untouched(b, &target);
    release(b, vec![source, target]);
}

pub fn gated_products_are_refused<B: ExpertRowsBackend>(b: &mut B) {
    let source = upload(b, &[0; 8192]);
    let mut target = upload(b, &[UNTOUCHED; 8192]);
    let gated = NumericalPrimitive::GatedProduct;
    let scalar = || Err(BackendError::ExpertScalar);
    // Name, features, limit, scales, bytes of gate, up and output, error.
    let cases = [
        (
            "no row",
            8,
            0.,
            vec![],
            [64, 64, 64],
            geometry_error(gated, NumericalGeometryFailure::ZeroDimension),
        ),
        (
            "65 rows",
            8,
            0.,
            vec![1.; 65],
            [2080; 3],
            geometry_error(gated, NumericalGeometryFailure::RowLimit),
        ),
        (
            "no feature",
            0,
            0.,
            vec![1.; 2],
            [0; 3],
            geometry_error(gated, NumericalGeometryFailure::ZeroDimension),
        ),
        (
            "too large",
            u64::MAX / 4,
            0.,
            vec![1.; 2],
            [64; 3],
            geometry_error(gated, NumericalGeometryFailure::Overflow),
        ),
        ("second scale", 8, 0., vec![1., f32::NAN], [64; 3], scalar()),
        ("limit below zero", 8, -1., vec![1.; 2], [64; 3], scalar()),
        (
            "limit without end",
            8,
            f32::INFINITY,
            vec![1.; 2],
            [64; 3],
            scalar(),
        ),
        (
            "gate",
            8,
            0.,
            vec![1.; 2],
            [32, 64, 64],
            span(NumericalOperand::Input, 64, 32),
        ),
        (
            "up",
            8,
            0.,
            vec![1.; 2],
            [64, 32, 64],
            span(NumericalOperand::Right, 64, 32),
        ),
        (
            "output",
            8,
            0.,
            vec![1.; 2],
            [64, 64, 32],
            span(NumericalOperand::Output, 64, 32),
        ),
    ];
    for (name, features, limit, scales, [gate, up, output], expected) in cases {
        let actual = b.execute_gated_product_rows(
            view_of(&source, 0, gate),
            view_of(&source, 0, up),
            features,
            limit,
            &scales,
            ok(DeviceAllocationViewMut::new(&mut target, 0, output)),
        );
        same(name, actual, expected);
    }
    untouched(b, &target);
    release(b, vec![source, target]);
}

pub fn accumulations_are_refused<B: ExpertRowsBackend>(b: &mut B) {
    use RowContribution::{First, Next};
    let source = upload(b, &[0; 8192]);
    let mut target = upload(b, &[UNTOUCHED; 8192]);
    let geometry = ok(RowAccumulationGeometry::new(8, 70));
    let residual = NumericalPrimitive::Residual;
    let many = (0..65).map(|row| Next { row }).collect();
    let cases = [
        (
            "no row",
            vec![],
            0,
            2240,
            geometry_error(residual, NumericalGeometryFailure::ZeroDimension),
        ),
        (
            "65 rows",
            many,
            2080,
            2240,
            geometry_error(residual, NumericalGeometryFailure::RowLimit),
        ),
        (
            "row outside the sums",
            vec![Next { row: 70 }],
            32,
            2240,
            Err(BackendError::ExpertRowOutOfRange { row: 70, rows: 70 }),
        ),
        (
            "row named twice",
            vec![First { row: 5 }, Next { row: 1 }, Next { row: 5 }],
            96,
            2240,
            Err(BackendError::RepeatedSumRow { row: 5 }),
        ),
        (
            "contributions",
            vec![Next { row: 0 }; 1],
            64,
            2240,
            span(NumericalOperand::Input, 32, 64),
        ),
        (
            "sums",
            vec![Next { row: 0 }],
            32,
            2208,
            span(NumericalOperand::Output, 2240, 2208),
        ),
    ];
    for (name, rows, contributions, sums, expected) in cases {
        let actual = b.execute_row_accumulation(
            view_of(&source, 0, contributions),
            &rows,
            geometry,
            ok(DeviceAllocationViewMut::new(&mut target, 0, sums)),
        );
        same(name, actual, expected);
    }
    untouched(b, &target);
    release(b, vec![source, target]);
}

fn untouched<B: ExpertRowsBackend>(b: &mut B, target: &B::Allocation) {
    ok(b.wait());
    let expected = u32::from_le_bytes([UNTOUCHED; 4]);
    assert!(read(b, target).iter().all(|v| v.to_bits() == expected));
}
