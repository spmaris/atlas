#[path = "support/numerical.rs"]
mod support;
use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;
#[test]
fn single_token_attention_has_one_key_per_head_and_preserves_head_order() {
    let mut b = ReferenceDeviceMemory::new();
    let q = allocation(&mut b, &bytes(&[1., 2., -1., 3.]));
    let k = allocation(&mut b, &bytes(&[3., -2., 1., 5.]));
    let v = allocation(&mut b, &bytes(&[7., 8., 9., 10.]));
    let mut y = allocation(&mut b, &[0; 16]);
    ok(b.execute_single_token_attention(
        ok(DeviceAllocationView::new(&q, 0, 16)),
        ok(DeviceAllocationView::new(&k, 0, 16)),
        ok(DeviceAllocationView::new(&v, 0, 16)),
        2,
        2,
        ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
    ));
    ok(b.synchronize_attention());
    assert_eq!(
        ok(b.read_allocation_bytes(&y, 0, 16)),
        bytes(&[7., 8., 9., 10.])
    );
}
#[test]
fn attention_rejects_zero_overflow_and_each_truncated_operand_before_writing() {
    let mut b = ReferenceDeviceMemory::new();
    let q = allocation(&mut b, &[0; 16]);
    let k = allocation(&mut b, &[0; 16]);
    let v = allocation(&mut b, &[0; 16]);
    let mut y = allocation(&mut b, &[0xaa; 16]);
    for (heads, width, ql, kl, vl, yl) in [
        (0, 2, 16, 16, 16, 16),
        (2, 0, 16, 16, 16, 16),
        (u64::MAX, 2, 16, 16, 16, 16),
        (2, 2, 12, 16, 16, 16),
        (2, 2, 16, 12, 16, 16),
        (2, 2, 16, 16, 12, 16),
        (2, 2, 16, 16, 16, 12),
    ] {
        assert!(
            b.execute_single_token_attention(
                ok(DeviceAllocationView::new(&q, 0, ql)),
                ok(DeviceAllocationView::new(&k, 0, kl)),
                ok(DeviceAllocationView::new(&v, 0, vl)),
                heads,
                width,
                ok(DeviceAllocationViewMut::new(&mut y, 0, yl))
            )
            .is_err()
        );
        assert_eq!(ok(b.read_allocation_bytes(&y, 0, 16)), [0xaa; 16]);
    }
}
