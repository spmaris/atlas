#[path = "support/numerical.rs"]
mod support;
use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;
#[test]
fn rotary_uses_adjacent_pairs_per_head_and_copies_the_unrotated_suffix() {
    let mut b = ReferenceDeviceMemory::new();
    let x = allocation(&mut b, &bytes(&[1., 0., 3., 4., 0., 1., 7., 8.]));
    let mut y = allocation(&mut b, &[0; 32]);
    for position in [0, 1] {
        let p = ok(RotaryParameters::new(2, 4, 2, 10000., position));
        ok(b.execute_rotary(
            ok(DeviceAllocationView::new(&x, 0, 32)),
            p,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 32)),
        ));
        ok(b.synchronize_rotary());
        let expected = if position == 0 {
            [1., 0., 3., 4., 0., 1., 7., 8.]
        } else {
            [
                0.5403023,
                0.84147096,
                3.,
                4.,
                -0.84147096,
                0.5403023,
                7.,
                8.,
            ]
        };
        let actual = ok(b.read_allocation_bytes(&y, 0, 32));
        for (a, e) in actual.chunks_exact(4).zip(expected) {
            assert!((f32::from_le_bytes(ok(a.try_into())) - e).abs() < 1e-6);
        }
    }
}
#[test]
fn rotary_rejects_invalid_geometry_position_base_and_truncated_output() {
    for (heads, width, rot, base, pos) in [
        (0, 4, 2, 10000., 0),
        (2, 0, 2, 10000., 0),
        (u64::MAX, 4, 2, 10000., 0),
        (1, 4, 0, 10000., 0),
        (1, 4, 3, 10000., 0),
        (1, 4, 6, 10000., 0),
        (1, 4, 2, 1., 0),
        (1, 4, 2, f32::INFINITY, 0),
        (1, 4, 2, 10000., 16_777_217),
    ] {
        assert!(RotaryParameters::new(heads, width, rot, base, pos).is_err());
    }
    let mut b = ReferenceDeviceMemory::new();
    let x = allocation(&mut b, &bytes(&[1., 2., 3., 4.]));
    let mut y = allocation(&mut b, &[0xaa; 16]);
    assert!(
        b.execute_rotary(
            ok(DeviceAllocationView::new(&x, 0, 16)),
            ok(RotaryParameters::new(1, 4, 2, 10000., 0)),
            ok(DeviceAllocationViewMut::new(&mut y, 0, 12))
        )
        .is_err()
    );
    assert_eq!(ok(b.read_allocation_bytes(&y, 0, 16)), [0xaa; 16]);
}
