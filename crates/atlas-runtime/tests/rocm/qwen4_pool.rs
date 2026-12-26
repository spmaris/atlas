//! The Qwen4 buffer pool on ROCm: bounded, and no stale reads (ignored: needs ROCm).

use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{LinearArithmetic, Summation};
use atlas_runtime::Runtime;
use atlas_testkit::ok;

use super::qwen4_reuse::{checkpoint, runtime_with_kv};
#[path = "../runtime/qwen4_pool_cases.rs"]
mod cases;

type Rt = Runtime<RocmDeviceMemory>;

fn each(check: impl Fn(&dyn Fn() -> Rt)) {
    for packed in [false, true] {
        let directory = checkpoint(packed);
        // The parallel order exists for packs only.
        let summations = match packed {
            true => &[Summation::Sequential, Summation::Parallel][..],
            false => &[Summation::Sequential],
        };
        for &summation in summations {
            for arithmetic in [LinearArithmetic::Precise, LinearArithmetic::Fast] {
                check(&|| {
                    let mut runtime = runtime_with_kv(directory.path(), summation, 1 << 24);
                    runtime.set_linear_arithmetic(arithmetic);
                    if packed {
                        ok(runtime.preload_required_weights());
                        ok(runtime.preload_routed_weights());
                    }
                    runtime
                });
            }
        }
    }
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_stream_set_s_pool_keeps_one_size_per_use() {
    each(|make| cases::streams_keep_one_size_per_use(make));
}

#[test]
#[ignore = "needs ROCm"]
fn rocm_a_kept_sequence_s_pool_keeps_one_size_per_use() {
    each(|make| cases::a_kept_sequence_keeps_one_size_per_use(make));
}
