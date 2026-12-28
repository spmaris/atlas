use atlas_backend::*;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_backend_rocm::{ROCM_BACKEND, RocmBackend, RocmDeviceMemory};
use atlas_testkit::backend::expert_rows::*;
use atlas_testkit::backend::expert_rows_refusals::*;
use atlas_testkit::ok;

fn open() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}
fn raw(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
/// 64 numbers of a block of 66 rows: out of order, all kinds, one of them twice.
fn numbers() -> Vec<u32> {
    (0..64)
        .map(|k| if k == 40 { 5 } else { (k * 25 + 5) % 66 })
        .collect()
}

/// The shapes of a real expert against the CPU reference, for a single row, a
/// pair, a piece that is not full and a whole call.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_products_over_rows_equal_the_cpu_reference() {
    let (mut cpu, mut rocm) = (ReferenceDeviceMemory::new(), open());
    let numbers = numbers();
    for (columns, rows) in [(5120, 2304), (2304, 5120)] {
        let p = RowProduct::quantized(&mut cpu, columns, rows, 66, 128);
        let expected = bits(&p.run(&mut cpu, &numbers, 0, true));
        let numeric = expected.iter().filter(|v| **v != 0x7fc0_0000).count();
        assert!(numeric * 10 > expected.len() * 9, "too many NaN: {numeric}");
        for k in [1, 2, 3, 5, 63, 64] {
            let actual = bits(&p.run(&mut rocm, &numbers[..k], 0, true));
            assert!(actual == expected[..k * rows], "{columns}x{rows}, {k} rows");
        }
    }
}

/// Forms the block kernel does not take, no activation scales, activation blocks
/// of 32, and operands at an offset, against single-row calls on the same device.
#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_products_over_rows_equal_single_rows_in_every_form() {
    let mut b = open();
    let numbers = numbers();
    for (columns, rows, block) in [
        (34, 5, None),
        (32, 1, Some(32)),
        (64, 65, Some(32)),
        (256, 130, Some(128)),
        (256, 64, Some(64)),
        (4096, 70, None),
    ] {
        let mut p = RowProduct::quantized(&mut b, columns, rows, 66, block.unwrap_or(columns));
        if block.is_none() {
            // Values with full mantissas, whose products are not exact.
            p.values = input_rows(columns, 66, 17);
            p.activation = None;
        }
        for offset in [0, 4, 16] {
            for k in [1, 2, 7, 64] {
                let expected = raw(&p.run(&mut b, &numbers[..k], offset, false));
                let actual = raw(&p.run(&mut b, &numbers[..k], offset, true));
                assert_eq!(actual, expected, "{columns}x{rows} {block:?} {offset} {k}");
            }
        }
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_gated_products_over_rows_equal_single_rows() {
    let mut b = open();
    for (features, rows) in [(1, 1), (255, 3), (257, 2), (2304, 64)] {
        let gate = input_rows(features, rows, 31);
        let up = input_rows(features, rows, 37);
        let scales: Vec<f32> = (0..rows).map(|row| 0.37 - row as f32 * 0.11).collect();
        for limit in [0., 0.5] {
            let expected = run_gated_product(&mut b, &gate, &up, limit, &scales, false);
            let actual = run_gated_product(&mut b, &gate, &up, limit, &scales, true);
            assert_eq!(raw(&actual), raw(&expected), "{features} {rows} {limit}");
        }
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_accumulation_equals_the_cpu_reference() {
    let (mut cpu, mut rocm) = (ReferenceDeviceMemory::new(), open());
    for (features, count) in [(1, 1), (255, 3), (257, 64), (5120, 64)] {
        let contributions = input_rows(features, count, 41);
        let sums = input_rows(features, 70, 43);
        let rows: Vec<_> = (0..count as u32)
            .map(|k| (k, (k * 23 + 2) % 70))
            .map(|(k, row)| match k % 3 {
                2 => RowContribution::First { row },
                _ => RowContribution::Next { row },
            })
            .collect();
        let expected = run_accumulation(&mut cpu, features, &contributions, &rows, &sums);
        let actual = run_accumulation(&mut rocm, features, &contributions, &rows, &sums);
        assert_eq!(bits(&actual), bits(&expected), "{features} {count}");
        assert!(count < 3 || raw(&actual).contains(&0x8000_0000));
    }
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_refuses_calls_that_do_not_fit() {
    let mut b = open();
    products_are_refused(&mut b);
    gated_products_are_refused(&mut b);
    accumulations_are_refused(&mut b);
}
