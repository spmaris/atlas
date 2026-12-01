use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;
#[path = "support/numerical.rs"]
mod support;
use support::*;
#[test]
fn dense_router_scores_have_exact_f32_bf16_oracle_and_explicit_readback() {
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let mut b = ReferenceDeviceMemory::new();
        let x = allocation(&mut b, &bytes(&[2., -1., 0.5]));
        let values = [1_f32, 2., 4., -2., 3., 8., 0., 0., 2.];
        let wbytes = if dtype == StoredDType::F32 {
            bytes(&values)
        } else {
            values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };
        let w = allocation(&mut b, &wbytes);
        let mut y = allocation(&mut b, &[0; 12]);
        ok(b.execute_linear_to_f32(
            ok(DeviceAllocationView::new(&x, 0, 12)),
            ok(DeviceAllocationView::new(&w, 0, wbytes.len() as u64)),
            3,
            3,
            dtype,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 12)),
        ));
        ok(b.synchronize_linear_execution());
        let mut scores = [0.; 3];
        ok(b.read_router_scores(ok(DeviceAllocationView::new(&y, 0, 12)), &mut scores));
        ok(b.synchronize_router_score_readback());
        assert_eq!(scores, [2., -3., 1.]);
    }
}
#[test]
fn invalid_score_readback_and_injected_failures_never_publish_scores() {
    for sync in [false, true] {
        let faults = if sync {
            ReferenceFaultPlan::new().fail_synchronize_router_readback_on_call(1)
        } else {
            ReferenceFaultPlan::new().fail_router_readback_on_call(1)
        };
        let mut b = ReferenceDeviceMemory::with_fault_plan(faults);
        let y = allocation(&mut b, &bytes(&[2., 3.]));
        let mut scores = [-1.; 2];
        assert!(
            b.read_router_scores(ok(DeviceAllocationView::new(&y, 0, 4)), &mut scores)
                .is_err()
        );
        assert_eq!(scores, [-1.; 2]);
        let result = b.read_router_scores(ok(DeviceAllocationView::new(&y, 0, 8)), &mut scores);
        if sync {
            ok(result);
            assert!(b.synchronize_router_score_readback().is_err());
        } else {
            assert!(result.is_err());
            assert_eq!(scores, [-1.; 2]);
        }
    }
}

#[test]
fn bounded_f32_readback_validates_geometry_and_copies_logits() {
    let mut b = ReferenceDeviceMemory::new();
    let y = allocation(&mut b, &bytes(&[-0.5, 4.25, 1.0, 4.25]));
    let mut out = [0.0_f32; 4];
    ok(b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 16)), &mut out));
    ok(b.synchronize_f32_readback());
    assert_eq!(out, [-0.5, 4.25, 1.0, 4.25]);

    assert!(
        b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 16)), &mut [])
            .is_err()
    );
    assert!(
        b.read_f32_slice(ok(DeviceAllocationView::new(&y, 0, 12)), &mut out)
            .is_err()
    );
}
