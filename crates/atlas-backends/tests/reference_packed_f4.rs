use atlas_backends::*;
#[test]
fn every_packed_operand_checks_device_and_exact_span_before_backend_work() {
    for changed in 0..4 {
        for foreign in [false, true] {
            let mut b = ReferenceDeviceMemory::new();
            let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 128);
            let lengths = [8, 2, 2, 8];
            let mut buffers = vec![];
            for i in 0..4 {
                buffers.push(alloc(
                    if foreign && i == changed {
                        &mut other
                    } else {
                        &mut b
                    },
                    &[0xaa; 8],
                ));
            }
            let n = |i: usize| {
                if !foreign && i == changed {
                    lengths[i] - 1
                } else {
                    lengths[i]
                }
            };
            let before = ok(b.probe().timeline()).len();
            let (mut output, inputs) = (buffers.pop().expect("output"), buffers);
            assert!(
                b.execute_packed_f4_to_f32(
                    ok(DeviceAllocationView::new(&inputs[0], 0, n(0))),
                    ok(DeviceAllocationView::new(&inputs[1], 0, n(1))),
                    ok(DeviceAllocationView::new(&inputs[2], 0, n(2))),
                    ok(PackedF4Geometry::new(2, 2)),
                    ok(DeviceAllocationViewMut::new(&mut output, 0, n(3)))
                )
                .is_err()
            );
            assert_eq!(ok(b.probe().timeline()).len(), before);
            assert_eq!(
                ok(if foreign && changed == 3 {
                    other.read_allocation_bytes(&output, 0, 8)
                } else {
                    b.read_allocation_bytes(&output, 0, 8)
                }),
                [0xaa; 8]
            );
        }
    }
}
#[test]
fn every_nibble_and_scale_endpoint_has_an_explicit_numeric_interpretation() {
    let mut b = ReferenceDeviceMemory::new();
    let mut x = alloc(&mut b, &[1_f32.to_le_bytes(), 0_f32.to_le_bytes()].concat());
    let w: Vec<_> = (0..16).collect();
    let mut w = alloc(&mut b, &w);
    let mut s = alloc(&mut b, &[127; 16]);
    let mut out = alloc(&mut b, &[0; 64]);
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&x, 0, 8)),
        ok(DeviceAllocationView::new(&w, 0, 16)),
        ok(DeviceAllocationView::new(&s, 0, 16)),
        ok(PackedF4Geometry::new(2, 16)),
        ok(DeviceAllocationViewMut::new(&mut out, 0, 64)),
    ));
    for (v, e) in ok(b.read_allocation_bytes(&out, 0, 64))
        .chunks_exact(4)
        .zip([
            0_f32, 0.5, 1., 1.5, 2., 3., 4., 6., 0., -0.5, -1., -1.5, -2., -3., -4., -6.,
        ])
    {
        assert_eq!(f32::from_le_bytes(ok(v.try_into())), e);
    }
    for scale in [0, 254, 255] {
        ok(b.populate_device_allocation_from_host(&mut w, 0, &[2; 16]));
        ok(b.populate_device_allocation_from_host(&mut s, 0, &[scale; 16]));
        ok(b.execute_packed_f4_to_f32(
            ok(DeviceAllocationView::new(&x, 0, 8)),
            ok(DeviceAllocationView::new(&w, 0, 16)),
            ok(DeviceAllocationView::new(&s, 0, 16)),
            ok(PackedF4Geometry::new(2, 16)),
            ok(DeviceAllocationViewMut::new(&mut out, 0, 64)),
        ));
        let data = ok(b.read_allocation_bytes(&out, 0, 64));
        let value = f32::from_le_bytes(ok(data[..4].try_into()));
        match scale {
            0 => assert_eq!(value, f32::from_bits(0x00400000)),
            254 => assert_eq!(value, 2_f32.powi(127)),
            _ => assert!(value.is_nan()),
        }
    }
    for a in [&mut x, &mut w, &mut s, &mut out] {
        ok(b.release_device_allocation(a));
    }
}
fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    r.unwrap()
}
fn alloc(b: &mut ReferenceDeviceMemory, v: &[u8]) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(v.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, v));
    a
}
#[test]
fn packed_nibbles_and_e8m0_scales_produce_literal_rows() {
    let mut b = ReferenceDeviceMemory::new();
    let mut input = alloc(&mut b, &[1_f32.to_le_bytes(); 32].concat());
    let mut weights = alloc(
        &mut b,
        &[
            vec![0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe],
            vec![0; 8],
            vec![0x22; 16],
        ]
        .concat(),
    );
    let mut scales = alloc(&mut b, &[127, 128]);
    let mut output = alloc(&mut b, &[0xaa; 8]);
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 128)),
        ok(DeviceAllocationView::new(&weights, 0, 32)),
        ok(DeviceAllocationView::new(&scales, 0, 2)),
        ok(PackedF4Geometry::new(32, 2)),
        ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
    ));
    ok(b.synchronize_packed_f4());
    assert_eq!(
        ok(b.read_allocation_bytes(&output, 0, 8)),
        [0_f32.to_le_bytes(), 64_f32.to_le_bytes()].concat()
    );
    for a in [&mut input, &mut weights, &mut scales, &mut output] {
        ok(b.release_device_allocation(a));
    }
}
#[test]
fn partial_scale_blocks_and_low_first_order_are_not_transposed() {
    let mut b = ReferenceDeviceMemory::new();
    let input: Vec<u8> = [2_f32, 3.].into_iter().flat_map(f32::to_le_bytes).collect();
    let mut input = alloc(&mut b, &input);
    let mut weights = alloc(&mut b, &[0x21, 0xa9]);
    let mut scales = alloc(&mut b, &[128, 126]);
    let mut output = alloc(&mut b, &[0; 8]);
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 8)),
        ok(DeviceAllocationView::new(&weights, 0, 2)),
        ok(DeviceAllocationView::new(&scales, 0, 2)),
        ok(PackedF4Geometry::new(2, 2)),
        ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
    ));
    assert_eq!(
        ok(b.read_allocation_bytes(&output, 0, 8)),
        [8_f32.to_le_bytes(), (-2_f32).to_le_bytes()].concat()
    );
    for a in [&mut input, &mut weights, &mut scales, &mut output] {
        ok(b.release_device_allocation(a));
    }
    for (n, m) in [(0, 1), (1, 2), (u64::MAX - 1, 2), (2, 0)] {
        assert!(PackedF4Geometry::new(n, m).is_err());
    }
}
/// Columns above one 32-column scale block: the oracle (`gemm_rows` Fp4 arm)
/// sums each block from zero over the unscaled E2M1 values in ascending column
/// order, multiplies that partial by the block's E8M0 scale and only then adds
/// it to the row accumulator. The flat `sum += x * (v * scale)` order differs
/// once a block partial is rounded into a larger accumulator.
#[test]
fn blocks_are_summed_unscaled_then_scaled_then_accumulated() {
    let mut b = ReferenceDeviceMemory::new();
    let tiny = 3.0 * 2_f32.powi(-26);
    let mut x = [0_f32; 34];
    x[0] = 1.0;
    x[32] = tiny;
    x[33] = tiny;
    let input: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut row = vec![0_u8; 17];
    row[0] = 0x02; // column 0 = 1.0, column 1 = 0.0
    row[16] = 0x22; // columns 32 and 33 = 1.0
    let weights: Vec<u8> = [row.clone(), row].concat();
    let mut input = alloc(&mut b, &input);
    let mut weights = alloc(&mut b, &weights);
    let mut scales = alloc(&mut b, &[127, 127, 127, 128]);
    let mut output = alloc(&mut b, &[0xaa; 8]);
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&input, 0, 136)),
        ok(DeviceAllocationView::new(&weights, 0, 34)),
        ok(DeviceAllocationView::new(&scales, 0, 4)),
        ok(PackedF4Geometry::new(34, 2)),
        ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
    ));
    ok(b.synchronize_packed_f4());
    let bytes = ok(b.read_allocation_bytes(&output, 0, 8));
    let first = f32::from_le_bytes(ok(bytes[..4].try_into()));
    let second = f32::from_le_bytes(ok(bytes[4..].try_into()));
    // 1 + 1.5 * 2^-24 rounds to 1 + 2^-23; flat order would stay at 1.0.
    assert_eq!(first.to_bits(), (1.0_f32 + 2_f32.powi(-23)).to_bits());
    // 1 + 1.5 * 2^-23 is a tie that rounds to even, 1 + 2^-22; flat order gives 1.0.
    assert_eq!(second.to_bits(), (1.0_f32 + 2_f32.powi(-22)).to_bits());
    for a in [&mut input, &mut weights, &mut scales, &mut output] {
        ok(b.release_device_allocation(a));
    }
}
