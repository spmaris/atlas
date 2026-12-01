#[path = "support/numerical.rs"]
mod support;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;
use support::*;
#[test]
fn rms_normalization_matches_literal_f32_and_bf16_oracle() {
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let mut b = ReferenceDeviceMemory::new();
        let x = allocation(&mut b, &bytes(&[1., 1., 1., 1.]));
        let wbytes = if dtype == StoredDType::F32 {
            bytes(&[2., 4., 6., 8.])
        } else {
            [0x4000_u16, 0x4080, 0x40c0, 0x4100]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect()
        };
        let w = allocation(&mut b, &wbytes);
        let mut y = allocation(&mut b, &[0xaa; 16]);
        ok(b.execute_rms_normalization(
            ok(DeviceAllocationView::new(&x, 0, 16)),
            ok(DeviceAllocationView::new(&w, 0, wbytes.len() as u64)),
            4,
            dtype,
            3.,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
        ));
        ok(b.synchronize_rms_normalization());
        assert_eq!(
            ok(b.read_allocation_bytes(&y, 0, 16)),
            bytes(&[1., 2., 3., 4.])
        );
    }
}
#[test]
fn normalization_invalid_dimensions_dtype_epsilon_and_spans_do_not_write() {
    let mut b = ReferenceDeviceMemory::new();
    let x = allocation(&mut b, &[0; 16]);
    let w = allocation(&mut b, &[0; 16]);
    let mut y = allocation(&mut b, &[0xaa; 16]);
    for (n, dtype, eps, xlen, wlen, ylen) in [
        (0, StoredDType::F32, 1., 16, 16, 16),
        (u64::MAX, StoredDType::F32, 1., 16, 16, 16),
        (4, StoredDType::U8, 1., 16, 16, 16),
        (4, StoredDType::F32, 0., 16, 16, 16),
        (4, StoredDType::F32, f32::NAN, 16, 16, 16),
        (4, StoredDType::F32, 1., 12, 16, 16),
        (4, StoredDType::F32, 1., 16, 12, 16),
        (4, StoredDType::F32, 1., 16, 16, 12),
    ] {
        let before = ok(b.probe().timeline()).len();
        assert!(
            b.execute_rms_normalization(
                ok(DeviceAllocationView::new(&x, 0, xlen)),
                ok(DeviceAllocationView::new(&w, 0, wlen)),
                n,
                dtype,
                eps,
                ok(DeviceAllocationViewMut::new(&mut y, 0, ylen))
            )
            .is_err()
        );
        assert_eq!(ok(b.probe().timeline()).len(), before);
        assert_eq!(ok(b.read_allocation_bytes(&y, 0, 16)), [0xaa; 16]);
    }
}
