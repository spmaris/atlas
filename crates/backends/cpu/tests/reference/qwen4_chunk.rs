//! The refusals of the same-sequence indexer score and selected attention calls.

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
