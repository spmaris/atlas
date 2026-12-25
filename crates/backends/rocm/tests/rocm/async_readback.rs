use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn open() -> RocmDeviceMemory {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    ok(RocmDeviceMemory::open(device))
}

fn upload(b: &mut RocmDeviceMemory, data: &[u8]) -> RocmAllocation {
    let mut allocation = ok(b.allocate_device_bytes(data.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut allocation, 0, data));
    allocation
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_async_readback_is_ordered_before_later_kernels_and_bit_equal() {
    let mut b = open();
    let input = upload(&mut b, &bytes(&[2., -1., 0.5]));
    let weights = upload(&mut b, &bytes(&[1_f32, 2., 4., 0., 0., 4., 0., 0., -2.]));
    let mut y = upload(&mut b, &bytes(&[7., 8., 9.]));
    ok(b.wait());

    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    ok(b.execute_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 12)),
        ok(DeviceAllocationView::new(&weights, 0, 36)),
        3,
        3,
        StoredDType::F32,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 12)),
    ));
    let mut before = [0.0_f32; 3];
    ok(b.finish_read_f32(pending, &mut before));
    assert_eq!(before, [7., 8., 9.]);
    ok(b.wait());
    let mut after = [0.0_f32; 3];
    ok(b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 12)), &mut after));
    assert_eq!(after, [2., 2., -1.]);

    // A larger readback regrows the pinned buffer; a begun, never finished readback is
    // superseded by the next begin.
    let wide: Vec<f32> = (0..5000_u32)
        .map(|i| f32::from_bits(0x3f80_0000 ^ i.wrapping_mul(2_654_435_761) >> 9))
        .collect();
    let big = upload(&mut b, &bytes(&wide));
    let _dropped = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&big, 0, 20_000)), 5000));
    let mut async_out = vec![0.0_f32; 5000];
    ok(b.finish_read_f32(pending, &mut async_out));
    let mut blocking = vec![0.0_f32; 5000];
    ok(b.read_f32_slice(
        ok(DeviceAllocationView::new(&big, 0, 20_000)),
        &mut blocking,
    ));
    assert!(
        async_out
            .iter()
            .zip(&wide)
            .zip(&blocking)
            .all(|((a, w), c)| a.to_bits() == w.to_bits() && a.to_bits() == c.to_bits())
    );
    let stale = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    let _latest = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 3));
    assert!(b.finish_read_f32(stale, &mut before).is_err());
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_async_rows_readback_splits_the_flat_read_and_rejects_bad_tickets() {
    let mut b = open();
    let values: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 1.0).collect();
    let y = upload(&mut b, &bytes(&values));
    ok(b.wait());
    let view = || ok(DeviceAllocationView::new(&y, 0, 48));

    let pending = ok(b.begin_read_f32(view(), 12));
    let rows = ok(b.finish_read_f32_rows(pending, 12, 4));
    let pending = ok(b.begin_read_f32(view(), 12));
    let mut flat = [0.0_f32; 12];
    ok(b.finish_read_f32(pending, &mut flat));
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.len() == 4));
    assert!(
        rows.concat()
            .iter()
            .zip(&flat)
            .all(|(a, c)| a.to_bits() == c.to_bits())
    );

    let pending = ok(b.begin_read_f32(view(), 12));
    assert!(b.finish_read_f32_rows(pending, 11, 1).is_err());
    let pending = ok(b.begin_read_f32(view(), 12));
    assert!(b.finish_read_f32_rows(pending, 12, 5).is_err());
    let stale = ok(b.begin_read_f32(view(), 12));
    let _latest = ok(b.begin_read_f32(view(), 12));
    assert!(b.finish_read_f32_rows(stale, 12, 4).is_err());
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_greedy_rows_equal_the_host_pick() {
    let mut b = open();
    let nan = f32::from_bits(0x7fc0_0001);
    let wide: Vec<f32> = (0..3000_u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32 - 2000.0)
        .collect();
    let mut tied = vec![-1.0_f32; 3000];
    tied[2047] = 5.0;
    tied[1024] = 5.0;
    tied[2999] = 5.0;
    let mut zeros = vec![-1.0_f32; 3000];
    zeros[7] = -0.0;
    zeros[2500] = 0.0;
    zeros[9] = 0.0;
    let mut bad = wide.clone();
    bad[2048] = f32::INFINITY;
    bad[1500] = nan;
    bad[2900] = f32::NEG_INFINITY;
    let rows = [wide, tied, zeros, bad];
    let flat: Vec<f32> = rows.concat();
    let y = upload(&mut b, &bytes(&flat));
    ok(b.wait());
    let view = ok(DeviceAllocationView::new(&y, 0, flat.len() as u64 * 4));
    let picks = ok(b.greedy_rows(view, 3000, rows.len()));
    let bits = |picks: Vec<(GreedyPick, f32)>| -> Vec<(GreedyPick, u32)> {
        picks.into_iter().map(|(p, v)| (p, v.to_bits())).collect()
    };
    let expected: Vec<_> = rows.iter().map(|r| pick_greedy_logit(r).unwrap()).collect();
    assert_eq!(bits(picks.clone()), bits(expected));
    assert_eq!(picks[1], (GreedyPick::Token(1024), 5.0));
    assert_eq!(picks[2].0, GreedyPick::Token(7));
    assert_eq!(
        picks[3].0,
        GreedyPick::NonFinite {
            index: 1500,
            bits: nan.to_bits()
        }
    );
}

/// Rows longer than one 8192-value workgroup part, with the pick in every part, at part borders and tied across parts.
#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_greedy_rows_fold_the_parts_of_a_row_in_order() {
    let mut b = open();
    for n in [1_usize, 8_191, 8_192, 8_193, 16_385, 248_320] {
        let base: Vec<f32> = (0..n as u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 20) as f32 - 5000.0)
            .collect();
        let mut rows = vec![base.clone()];
        let spots = [0, 8_191, 8_192, 16_383, 16_384, n / 2, n - 1];
        for (number, &at) in spots.iter().enumerate().filter(|(_, at)| **at < n) {
            let mut alone = base.clone();
            alone[at] = 9000.0;
            let mut tied = alone.clone();
            tied[n - 1] = 9000.0;
            let mut bad = tied.clone();
            bad[at] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][number % 3];
            bad[n - 1] = f32::NAN;
            rows.extend([alone, tied, bad]);
        }
        let y = upload(&mut b, &bytes(&rows.concat()));
        ok(b.wait());
        let view = ok(DeviceAllocationView::new(
            &y,
            0,
            (n * rows.len()) as u64 * 4,
        ));
        let picks = ok(b.greedy_rows(view, n, rows.len()));
        assert_eq!(picks.len(), rows.len());
        for (row, (got, values)) in picks.iter().zip(&rows).enumerate() {
            let want = pick_greedy_logit(values).unwrap();
            assert_eq!(got.0, want.0, "{n} values, row {row}");
            assert_eq!(got.1.to_bits(), want.1.to_bits(), "{n} values, row {row}");
        }
    }
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_top1_rows_equal_the_host_pick_and_the_probability_is_close() {
    let mut b = open();
    let nan = f32::from_bits(0x7fc0_0001);
    let n = 248_320_usize;
    let mut seed = 0x9e37_79b9_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1_u32 << 24) as f32
    };
    let random: Vec<f32> = (0..n).map(|_| next() * 24.0 - 12.0).collect();
    let peaked: Vec<f32> = (0..n)
        .map(|i| {
            if i == 123_456 {
                30.0
            } else {
                next() * 4.0 - 2.0
            }
        })
        .collect();
    let mut tied = vec![-1.0_f32; n];
    tied[247_000] = 5.0;
    tied[1_024] = 5.0;
    tied[n - 1] = 5.0;
    let mut zeros = vec![-1.0_f32; n];
    zeros[7] = -0.0;
    zeros[200_000] = 0.0;
    zeros[9] = 0.0;
    let mut bad = random.clone();
    bad[2_048] = f32::INFINITY;
    bad[1_500] = nan;
    bad[200_900] = f32::NEG_INFINITY;
    let mut infinite = random.clone();
    infinite[77_777] = f32::INFINITY;
    let rows = [random, peaked, tied, zeros, bad, infinite];
    let flat: Vec<f32> = rows.concat();
    let y = upload(&mut b, &bytes(&flat));
    ok(b.wait());
    let view = ok(DeviceAllocationView::new(&y, 0, flat.len() as u64 * 4));
    let tops = ok(b.top1_rows(view, n, rows.len()));
    let expected: Vec<(GreedyPick, f32)> = rows.iter().map(|r| pick_top1(r).unwrap()).collect();
    for (row, (got, want)) in tops.iter().zip(&expected).enumerate() {
        assert_eq!(got.0, want.0, "row {row}: pick");
        let difference = |value: f32, reference: f64| {
            if reference == 0.0 {
                f64::from(value.abs())
            } else {
                (f64::from(value) - reference).abs() / reference
            }
        };
        // The host's sequential F32 sum of 248320 terms is the noisier side, so the device is
        // also held to a sum in double.
        let exact = match got.0 {
            GreedyPick::Token(index) => {
                let top = rows[row][index as usize];
                1.0 / rows[row]
                    .iter()
                    .map(|v| f64::from((v - top).exp()))
                    .sum::<f64>()
            }
            GreedyPick::NonFinite { .. } => 0.0,
        };
        let (to_host, to_exact) = (
            difference(got.1, f64::from(want.1)),
            difference(got.1, exact),
        );
        println!(
            "row {row}: {:?} device {:e} host {:e} relative difference {to_host:e}, to the double sum {to_exact:e}",
            got.0, got.1, want.1
        );
        assert!(to_exact < 1e-6, "row {row}: probability {to_exact}");
        assert!(to_host < 5e-3, "row {row}: probability {to_host}");
    }
    assert_eq!(tops[2].0, GreedyPick::Token(1_024));
    assert_eq!(tops[3].0, GreedyPick::Token(7));
    assert_eq!(
        tops[4].0,
        GreedyPick::NonFinite {
            index: 1_500,
            bits: nan.to_bits()
        }
    );
    assert_eq!(
        tops[5].0,
        GreedyPick::NonFinite {
            index: 77_777,
            bits: f32::INFINITY.to_bits()
        }
    );
    assert_eq!(tops[4].1, 0.0);
}

/// One row of `n` logits of the given kind, with the special values placed relative to `n` and to the
/// kernel's 2048-value segments; positions past the row are dropped.
fn top1_row(kind: usize, n: usize, next: &mut impl FnMut() -> f32) -> Vec<f32> {
    let mut row: Vec<f32> = (0..n).map(|_| next() * 16.0 - 8.0).collect();
    fn set(row: &mut [f32], at: usize, value: f32) {
        if at < row.len() {
            row[at] = value;
        }
    }
    let nan = f32::from_bits(0x7fc0_0001);
    match kind {
        // Equal maxima in different segments, and two inside one segment.
        0 => {
            for at in [n / 3, 2 * n / 3, n - 1, 5_000, 9_000, 5, 9] {
                set(&mut row, at, 20.0);
            }
        }
        // Equal maxima on both sides of segment borders.
        1 => {
            for at in [4_096, 4_095, 2_048, 2_047, n.saturating_sub(2)] {
                set(&mut row, at, 20.0);
            }
        }
        // -0.0 and +0.0 tie as the maximum; the lowest wins either way round.
        2 => {
            row.iter_mut().for_each(|v| *v = -1.0);
            for (at, value) in [(n / 2, 0.0), (7, -0.0), (n / 4, 0.0), (n - 1, -0.0)] {
                set(&mut row, at, value);
            }
        }
        // Infinity below a NaN, in different segments, and a non-finite after the maximum.
        3 => {
            set(&mut row, n / 5, 30.0);
            set(&mut row, 3 * n / 4, nan);
            set(&mut row, n / 2, f32::INFINITY);
            set(&mut row, n - 1, f32::NEG_INFINITY);
        }
        // A single NaN after the maximum.
        4 => {
            set(&mut row, 1, 30.0);
            set(&mut row, n - 1, nan);
        }
        // Every value equal.
        5 => row.iter_mut().for_each(|v| *v = 0.25),
        // Equal maxima that are also the last values, with a negative-infinity at the front.
        6 => {
            set(&mut row, 0, f32::NEG_INFINITY);
            set(&mut row, n - 1, 20.0);
            set(&mut row, n.saturating_sub(2049), 20.0);
        }
        _ => {}
    }
    row
}

#[test]
#[ignore = "requires accessible ROCm ordinal and /dev/kfd"]
fn rocm_top1_rows_match_the_host_pick_exactly_over_sizes_ties_and_row_counts() {
    let mut b = open();
    let mut seed = 0x1357_9bdf_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1_u32 << 24) as f32
    };
    let kinds = 7;
    for (size_index, n) in [1_usize, 7, 4_095, 4_096, 4_097, 100_003, 248_320]
        .into_iter()
        .enumerate()
    {
        for count in [1_usize, 2, 3, 5] {
            let rows: Vec<Vec<f32>> = (0..count)
                .map(|r| top1_row((size_index + 3 * count + r) % kinds, n, &mut next))
                .collect();
            let flat: Vec<f32> = rows.concat();
            let y = upload(&mut b, &bytes(&flat));
            ok(b.wait());
            let view = ok(DeviceAllocationView::new(&y, 0, flat.len() as u64 * 4));
            let tops = ok(b.top1_rows(view, n, count));
            assert_eq!(tops.len(), count);
            for (row, got) in tops.iter().enumerate() {
                let want = pick_top1(&rows[row]).unwrap();
                let at = format!("n {n} rows {count} row {row}");
                assert_eq!(got.0, want.0, "{at}: pick");
                let exact = match got.0 {
                    GreedyPick::Token(index) => {
                        let top = rows[row][index as usize];
                        1.0 / rows[row]
                            .iter()
                            .map(|v| f64::from((v - top).exp()))
                            .sum::<f64>()
                    }
                    GreedyPick::NonFinite { .. } => 0.0,
                };
                if exact == 0.0 {
                    assert_eq!(got.1, 0.0, "{at}: probability");
                } else {
                    let to_exact = (f64::from(got.1) - exact).abs() / exact;
                    let to_host = (f64::from(got.1) - f64::from(want.1)).abs() / f64::from(want.1);
                    assert!(to_exact < 1e-6, "{at}: probability {to_exact}");
                    assert!(
                        to_host < 5e-3,
                        "{at}: probability against the host {to_host}"
                    );
                }
            }
        }
    }
}
