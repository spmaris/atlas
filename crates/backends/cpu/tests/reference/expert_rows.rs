use atlas_backend::*;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_testkit::backend::expert_rows::*;
use atlas_testkit::backend::expert_rows_refusals::*;
use atlas_testkit::ok;

/// The product as its definition says, written without the backend.
fn defined(p: &RowProduct, numbers: &[u32]) -> Vec<f32> {
    let magnitudes = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];
    let blocks = p.columns.div_ceil(32);
    let mut result = Vec::new();
    for number in numbers {
        let number = *number as usize;
        for row in 0..p.rows {
            let mut sum = 0_f32;
            for block in 0..blocks {
                let mut partial = 0_f32;
                for c in block * 32..(block * 32 + 32).min(p.columns) {
                    let byte = p.codes[row * p.columns / 2 + c / 2];
                    let code = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
                    let magnitude: f32 = magnitudes[usize::from(code & 7)];
                    let weight = if code & 8 == 0 { magnitude } else { -magnitude };
                    partial += p.values[number * p.columns + c] * weight;
                }
                if let Some((edge, scales)) = &p.activation {
                    partial *= scales[number * (p.columns / edge) + block * 32 / edge];
                }
                sum += partial
                    * match p.scales[row * blocks + block] {
                        0 => 2_f32.powi(-127),
                        255 => f32::NAN,
                        code => f32::from_bits(u32::from(code) << 23),
                    };
            }
            result.push(sum);
        }
    }
    result
}

#[test]
fn a_product_over_rows_follows_its_definition() {
    let mut b = ReferenceDeviceMemory::new();
    let numbers = [4, 0, 5, 5, 1, 2];
    let mut p = RowProduct::quantized(&mut b, 256, 9, 6, 128);
    assert_eq!(
        bits(&p.run(&mut b, &numbers, 0, true)),
        bits(&defined(&p, &numbers))
    );
    // No activation scales, and a last block that is not whole.
    p.activation = None;
    p.columns = 34;
    p.values = input_rows(34, 6, 3);
    (p.codes, p.scales) = packed_matrix(34, 9, 5);
    assert_eq!(
        bits(&p.run(&mut b, &numbers, 0, true)),
        bits(&defined(&p, &numbers))
    );
}

#[test]
fn each_row_of_a_gated_product_has_its_own_scale() {
    let mut b = ReferenceDeviceMemory::new();
    let gate = [1., 2., 1., 2., 1., 2.];
    let up = [1., -0.0, 1., -0.0, 1., -0.0];
    let result = run_gated_product(&mut b, &gate, &up, 0., &[1., 2., -4.], true);
    let silu = 1_f32 / (1. + (-1_f32).exp());
    let expected = [silu, -0.0, silu * 2., -0.0, silu * -4., 0.0];
    assert_eq!(bits(&result), bits(&expected));
}

#[test]
fn a_first_contribution_is_copied_and_a_later_one_added() {
    let mut b = ReferenceDeviceMemory::new();
    let rows = [
        RowContribution::First { row: 3 },
        RowContribution::Next { row: 0 },
        RowContribution::Next { row: 2 },
    ];
    let contributions = [-0.0, 7., 1., 2_f32.powi(-24), -0.0, -5.];
    let sums = [2., 1., 9., 9., 0.0, 5., f32::NAN, 4.];
    let result = run_accumulation(&mut b, 2, &contributions, &rows, &sums);
    // Row 1 is not named; 1 + 2^-24 is a tie and rounds to 1.
    assert_eq!(bits(&result), bits(&[3., 1., 9., 9., 0.0, 0.0, -0.0, 7.]));
}

#[test]
fn calls_that_do_not_fit_are_refused() {
    let mut b = ReferenceDeviceMemory::new();
    products_are_refused(&mut b);
    gated_products_are_refused(&mut b);
    accumulations_are_refused(&mut b);
}

#[test]
fn geometries_that_cannot_exist_are_refused() {
    let product = ok(PackedF4Geometry::new(64, 2));
    for (input_rows, reason) in [
        (0, NumericalGeometryFailure::ZeroDimension),
        (u64::MAX / 64, NumericalGeometryFailure::Overflow),
    ] {
        match PackedF4RowsGeometry::new(product, input_rows) {
            Err(BackendError::NumericalGeometry { reason: actual, .. }) => {
                assert_eq!(actual, reason);
            }
            other => panic!("{other:?}"),
        }
    }
    for (features, rows, reason) in [
        (0, 1, NumericalGeometryFailure::ZeroDimension),
        (1, 0, NumericalGeometryFailure::ZeroDimension),
        (u64::MAX / 8, 3, NumericalGeometryFailure::Overflow),
    ] {
        match RowAccumulationGeometry::new(features, rows) {
            Err(BackendError::NumericalGeometry { reason: actual, .. }) => {
                assert_eq!(actual, reason);
            }
            other => panic!("{other:?}"),
        }
    }
}
