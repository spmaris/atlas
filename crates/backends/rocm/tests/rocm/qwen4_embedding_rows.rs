//! `execute_embedding_to_f32_rows` equals one `execute_embedding_to_f32` per
//! row and copy, bit for bit.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_core::{StoredDType, TokenId};
use atlas_testkit::ok;

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_embedding_rows_equal_one_conversion_per_row() {
    let mut gpu = open_gpu();
    // (hidden, rows, copies): one row, a short and a full launch table, more
    // rows than one table holds, and widths off the block size.
    let shapes = [
        (2048, 1, 2),
        (2048, 17, 1),
        (2048, 64, 2),
        (300, 65, 3),
        (7, 130, 2),
    ];
    for (hidden, rows, copies) in shapes {
        let values = lcg(rows + hidden, (rows * hidden) as usize, 3.0);
        for (dtype, source) in [
            (StoredDType::F32, f32_bytes(&values)),
            (StoredDType::Bf16, bf16_bytes(&values)),
        ] {
            let row_bytes = source.len() as u64 / rows;
            let joined = upload(&mut gpu, &source);
            let bytes = copies * hidden * 4;
            let mut batched: Vec<_> = (0..rows).map(|_| zeros(&mut gpu, bytes)).collect();
            {
                let mut outputs: Vec<_> =
                    batched.iter_mut().map(|out| view_mut(out, bytes)).collect();
                ok(gpu.execute_embedding_to_f32_rows(
                    view(&joined, source.len() as u64),
                    hidden,
                    dtype,
                    copies,
                    &mut outputs,
                ));
            }
            for (row, got) in batched.iter().enumerate() {
                let mut single = zeros(&mut gpu, hidden * 4);
                ok(gpu.execute_embedding_to_f32(
                    view_at(&joined, row as u64 * row_bytes, row_bytes),
                    &[1, hidden],
                    dtype,
                    TokenId::new(0),
                    view_mut(&mut single, hidden * 4),
                ));
                let want = read_f32(&mut gpu, &single, hidden as usize);
                let got = read_f32(&mut gpu, got, (copies * hidden) as usize);
                for (copy, slot) in got.chunks(hidden as usize).enumerate() {
                    let d = diff(&format!("{dtype:?} row {row} copy {copy}"), slot, &want);
                    assert_eq!(d.exact, d.total, "{dtype:?} row {row} copy {copy}");
                }
            }
        }
    }
}
