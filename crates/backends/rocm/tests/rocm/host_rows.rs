//! Pinned host rows: the kind of memory really given, what may take them, and
//! that allocating and releasing them leaks nothing.

use super::qwen4_support::*;
use atlas_backend::*;
use atlas_testkit::ok;

/// HSA's global memory pool flags.
const FINE_GRAINED: u32 = 2;
const COARSE_GRAINED: u32 = 4;

/// Each child process has one setting of `HIP_HOST_COHERENT`, which HIP reads once.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_host_rows_are_coarse_grained_whatever_the_coherence_setting() {
    const CHILD: &str = "ATLAS_ROCM_HOST_ROWS_CHILD";
    let mut gpu = open_gpu();
    let mut rows = ok(gpu.allocate_host_rows(1 << 20));
    assert_eq!(rows.placement(), AllocationPlacement::PinnedHost);
    let flags = rows.host_rows_flags();
    let setting = std::env::var("HIP_HOST_COHERENT");
    println!("HIP_HOST_COHERENT {setting:?}: global_flags {flags:?}");
    assert!(
        flags.is_some_and(|f| f & COARSE_GRAINED != 0 && f & FINE_GRAINED == 0),
        "{flags:?}"
    );
    assert!(gpu.read(&rows, 1 << 20).iter().all(|byte| *byte == 0));
    ok(gpu.populate_device_allocation_from_host(&mut rows, 5, &[3; 7]));
    let mut copied = [1; 16];
    ok(gpu.copy_device_bytes_to_host(view(&rows, 16), &mut copied));
    assert_eq!(copied, [0, 0, 0, 0, 0, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0]);
    ok(gpu.release_device_allocation(&mut rows));
    assert!(rows.is_released());
    assert_eq!(rows.host_rows_flags(), None);
    assert!(matches!(
        gpu.release_device_allocation(&mut rows),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    let name = "host_rows::rocm_host_rows_are_coarse_grained_whatever_the_coherence_setting";
    for value in ["1", "0"] {
        let status = ok(std::process::Command::new(ok(std::env::current_exe()))
            .args(["--exact", name, "--ignored", "--nocapture"])
            .env(CHILD, "1")
            .env("HIP_HOST_COHERENT", value)
            .status());
        assert!(status.success(), "the child process failed: {value}");
    }
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_operations_outside_the_list_refuse_host_rows() {
    let mut gpu = open_gpu();
    let mut rows = ok(gpu.allocate_host_rows(32));
    let device = zeros(&mut gpu, 32);
    let mut output = zeros(&mut gpu, 32);
    let results = [
        gpu.execute_device_copy(view(&rows, 32), view_mut(&mut output, 32)),
        gpu.execute_device_copy(view(&device, 32), view_mut(&mut rows, 32)),
        gpu.execute_residual_add(
            view(&device, 32),
            view(&rows, 32),
            8,
            view_mut(&mut output, 32),
        ),
        gpu.read_f32_slice(view(&rows, 32), &mut [0.0; 8]),
    ];
    for result in results {
        assert!(
            matches!(result, Err(BackendError::HostRowsNotAccepted { .. })),
            "{result:?}"
        );
    }
    assert!(matches!(
        gpu.begin_read_f32(view(&rows, 32), 8),
        Err(BackendError::HostRowsNotAccepted { .. })
    ));
    ok(gpu.wait());
    assert_eq!(gpu.read(&output, 32), [0; 32]);
    assert_eq!(gpu.read(&rows, 32), [0; 32]);
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_an_impossible_host_rows_size_is_a_typed_error() {
    let mut gpu = open_gpu();
    assert!(matches!(
        gpu.allocate_host_rows(0),
        Err(BackendError::ZeroByteDeviceAllocation)
    ));
    let result = gpu.allocate_host_rows(1 << 50).map(|_| ());
    assert!(
        matches!(
            result,
            Err(BackendError::HipMemoryStatus {
                operation: DeviceMemoryOperation::Allocate,
                ..
            })
        ),
        "{result:?}"
    );
    let mut rows = ok(gpu.allocate_host_rows(4096));
    ok(gpu.populate_device_allocation_from_host(&mut rows, 0, &[5; 4096]));
    assert_eq!(gpu.read(&rows, 4096), [5; 4096]);
    ok(gpu.release_device_allocation(&mut rows));
}

/// Bytes the system could still hand out.
fn available_host_bytes() -> u64 {
    let meminfo = ok(std::fs::read_to_string("/proc/meminfo"));
    let kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|value| value.parse::<u64>().ok());
    let Some(kib) = kib else {
        unreachable!("/proc/meminfo has MemAvailable")
    };
    kib * 1024
}

/// The rounds would hold 3.1 GiB if nothing were freed; other processes move
/// the figure too, hence the bound.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_releasing_host_rows_returns_their_memory() {
    const BYTES: u64 = 16 << 20;
    const ROUNDS: u32 = 200;
    const BOUND: u64 = 1 << 30;
    let mut gpu = open_gpu();
    for _ in 0..3 {
        ok(gpu.allocate_host_rows(BYTES));
    }
    let before = available_host_bytes();
    for round in 0..ROUNDS {
        let mut rows = ok(gpu.allocate_host_rows(BYTES));
        // Half are left to the drop fallback.
        if round % 2 == 0 {
            ok(gpu.release_device_allocation(&mut rows));
        }
    }
    let lost = before.saturating_sub(available_host_bytes());
    assert!(lost < BOUND, "{lost} bytes less than before");
}
