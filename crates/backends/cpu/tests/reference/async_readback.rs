use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;

#[test]
fn async_f32_readback_matches_the_blocking_readback_and_rejects_a_wrong_output_length() {
    let mut b = ReferenceDeviceMemory::new();
    let y = allocation(&mut b, &bytes(&[-0.5, 4.25, 1.0, 4.25]));
    let mut blocking = [0.0_f32; 4];
    ok(b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 16)), &mut blocking));
    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 4));
    let mut out = [0.0_f32; 4];
    ok(b.finish_read_f32(pending, &mut out));
    assert_eq!(out.map(f32::to_bits), blocking.map(f32::to_bits));

    let pending = ok(b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 4));
    assert!(b.finish_read_f32(pending, &mut [0.0; 3]).is_err());
    assert!(
        b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 12)), 4)
            .is_err()
    );
    assert!(
        b.begin_read_f32(ok(DeviceAllocationView::new(&y, 0, 16)), 0)
            .is_err()
    );
}

#[test]
fn async_f32_rows_readback_splits_the_flat_read_and_rejects_a_mismatched_count() {
    let mut b = ReferenceDeviceMemory::new();
    let y = allocation(&mut b, &bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]));
    let view = || ok(DeviceAllocationView::new(&y, 0, 24));
    let pending = ok(b.begin_read_f32(view(), 6));
    let rows = ok(b.finish_read_f32_rows(pending, 6, 2));
    assert_eq!(rows, vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]);

    let pending = ok(b.begin_read_f32(view(), 6));
    assert!(b.finish_read_f32_rows(pending, 5, 1).is_err());
    let pending = ok(b.begin_read_f32(view(), 6));
    assert!(b.finish_read_f32_rows(pending, 6, 4).is_err());
    let pending = ok(b.begin_read_f32(view(), 6));
    assert!(b.finish_read_f32_rows(pending, 6, 0).is_err());
}

#[test]
fn greedy_rows_pick_the_lowest_maximum_and_the_lowest_non_finite_index() {
    let mut b = ReferenceDeviceMemory::new();
    let nan = f32::from_bits(0x7fc0_0001);
    let rows: [[f32; 5]; 6] = [
        [1.0, 3.0, 3.0, 2.0, -1.0],
        [-0.0, 0.0, -0.0, -1.0, -2.0],
        [0.0, -0.0, -5.0, -5.0, -5.0],
        [1.0, nan, 9.0, f32::INFINITY, nan],
        [1.0, 2.0, f32::NEG_INFINITY, nan, 0.0],
        [-3.0, -2.0, -2.5, -2.0, -9.0],
    ];
    let flat: Vec<f32> = rows.concat();
    let y = allocation(&mut b, &bytes(&flat));
    let view = || ok(DeviceAllocationView::new(&y, 0, 120));
    let picks = ok(b.greedy_rows(view(), 5, 6));
    assert_eq!(
        picks,
        vec![
            (GreedyPick::Token(1), 3.0),
            (GreedyPick::Token(0), -0.0),
            (GreedyPick::Token(0), 0.0),
            (
                GreedyPick::NonFinite {
                    index: 1,
                    bits: nan.to_bits()
                },
                0.0
            ),
            (
                GreedyPick::NonFinite {
                    index: 2,
                    bits: f32::NEG_INFINITY.to_bits()
                },
                0.0
            ),
            (GreedyPick::Token(1), -2.0),
        ]
    );
    assert!(b.greedy_rows(view(), 5, 7).is_err());
    assert!(b.greedy_rows(view(), 0, 6).is_err());
}

#[test]
fn top1_rows_pick_like_greedy_rows_with_the_softmax_probability_of_the_host_sum() {
    let mut b = ReferenceDeviceMemory::new();
    let nan = f32::from_bits(0x7fc0_0001);
    let rows: [[f32; 5]; 5] = [
        [1.0, 3.0, 3.0, 2.0, -1.0],
        [-0.0, 0.0, -0.0, -1.0, -2.0],
        [1.0, nan, 9.0, f32::INFINITY, nan],
        [-3.0, -2.0, -2.5, -2.0, -9.0],
        [4.0, 4.0, 4.0, 4.0, 4.0],
    ];
    let flat: Vec<f32> = rows.concat();
    let y = allocation(&mut b, &bytes(&flat));
    let view = || ok(DeviceAllocationView::new(&y, 0, 100));
    let tops = ok(b.top1_rows(view(), 5, 5));
    let expected: Vec<(GreedyPick, f32)> = rows.iter().map(|r| pick_top1(r).unwrap()).collect();
    assert_eq!(tops, expected);
    let picks = ok(b.greedy_rows(view(), 5, 5));
    assert!(tops.iter().map(|t| t.0).eq(picks.iter().map(|p| p.0)));
    assert_eq!(tops[0].0, GreedyPick::Token(1));
    assert_eq!(tops[1].0, GreedyPick::Token(0));
    assert_eq!(
        tops[2],
        (
            GreedyPick::NonFinite {
                index: 1,
                bits: nan.to_bits()
            },
            0.0
        )
    );
    assert_eq!(tops[4], (GreedyPick::Token(0), 0.2));
    let sum: f32 = rows[0].iter().map(|v| (v - 3.0).exp()).sum();
    assert_eq!(tops[0].1.to_bits(), (1.0 / sum).to_bits());
    assert!(b.top1_rows(view(), 5, 6).is_err());
    assert!(b.top1_rows(view(), 0, 5).is_err());
}
