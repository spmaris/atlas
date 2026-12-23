//! The refusals of the same-sequence indexer score and selected attention calls,
//! and the group selection rule.

use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};

#[test]
fn chunk_score_calls_refuse_no_rows_and_a_wrong_scores_span() {
    let mut b = ReferenceDeviceMemory::new();
    let g = ok(Qwen4IndexerGeometry::new(
        2,
        8,
        4,
        4,
        1e-6,
        1e4,
        3,
        ActivationPrecision::F32,
        StoredDType::F32,
    ));
    let query = allocation(&mut b, &bytes(&data(1, 16)));
    let norm = allocation(&mut b, &bytes(&data(2, 8)));
    let pooled = allocation(&mut b, &bytes(&data(3, 24)));
    let mut scores = allocation(&mut b, &[0; 24]);
    let queries = [ok(DeviceAllocationView::new(&query, 0, 64))];
    let norm = ok(DeviceAllocationView::new(&norm, 0, 32));
    let pooled = ok(DeviceAllocationView::new(&pooled, 0, 96));
    for (count, length) in [(0, 12), (1, 24), (1, 8)] {
        let target = ok(DeviceAllocationViewMut::new(&mut scores, 0, length));
        let result =
            b.execute_qwen4_indexer_score_sequence(&queries[..count], &norm, g, 7, &pooled, target);
        assert!(result.is_err(), "{count} rows, {length} score bytes");
    }
    let target = ok(DeviceAllocationViewMut::new(&mut scores, 0, 12));
    ok(b.execute_qwen4_indexer_score_sequence(&queries, &norm, g, 7, &pooled, target));
}

fn select(
    b: &mut ReferenceDeviceMemory,
    scores: &[f32],
    count: u64,
) -> Result<Vec<u32>, BackendError> {
    let total = scores.len() as u64;
    let source = allocation(b, &bytes(scores));
    let mut groups = allocation(b, &vec![0; (total.max(count) * 4) as usize]);
    match b.execute_qwen4_indexer_select(
        ok(DeviceAllocationView::new(&source, 0, total * 4)),
        count,
        ok(DeviceAllocationViewMut::new(&mut groups, 0, count * 4)),
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    let raw = ok(b.read_allocation_bytes(&groups, 0, count * 4));
    Ok(floats(&raw).into_iter().map(f32::to_bits).collect())
}

#[test]
fn group_selection_prefers_high_scores_then_low_indices_and_refuses_nan() {
    let mut b = ReferenceDeviceMemory::new();
    let scores = [0.5, 2.0, 0.5, -0.0, 0.0, 2.0];
    assert_eq!(ok(select(&mut b, &scores, 3)), [0, 1, 5]);
    assert_eq!(ok(select(&mut b, &scores, 5)), [0, 1, 2, 3, 5]);
    assert_eq!(ok(select(&mut b, &[0.0, -0.0], 1)), [0]);
    let ends = [f32::NEG_INFINITY, -1.0, f32::INFINITY, -2.0];
    assert_eq!(ok(select(&mut b, &ends, 3)), [1, 2, 3]);
    assert!(matches!(
        select(&mut b, &[1.0, f32::NAN], 1),
        Err(BackendError::NanGroupScore)
    ));
    assert!(select(&mut b, &scores, 0).is_err());
    assert!(select(&mut b, &scores, 7).is_err());
}
