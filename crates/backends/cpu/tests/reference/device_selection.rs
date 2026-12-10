use atlas_backend::{
    BackendError, BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceKind, DeviceSelection,
    select_device,
};
use atlas_backend_cpu::CpuBackend;

const ROCM_BACKEND: BackendKind = BackendKind::new("rocm");

const GIB: u64 = 1024 * 1024 * 1024;

fn device(backend: BackendKind, ordinal: u32, memory_gib: u64, kind: DeviceKind) -> DeviceInfo {
    DeviceInfo::new(
        DeviceId::new(backend, ordinal),
        format!("device-{backend:?}-{ordinal}"),
        Some("gfx-test".to_owned()),
        memory_gib * GIB,
        kind,
    )
}

fn gpu(ordinal: u32, memory_gib: u64, kind: DeviceKind) -> DeviceInfo {
    device(ROCM_BACKEND, ordinal, memory_gib, kind)
}

use atlas_testkit::ok as require_ok;

#[test]
fn automatic_selection_prefers_discrete_over_integrated() {
    let devices = vec![
        gpu(0, 32, DeviceKind::Integrated),
        gpu(1, 24, DeviceKind::Discrete),
    ];
    let selected = require_ok(select_device(&devices, DeviceSelection::Automatic));
    assert_eq!(selected.id(), DeviceId::new(ROCM_BACKEND, 1));
}

#[test]
fn automatic_selection_uses_memory_then_lower_ordinal_as_tie_breaks() {
    let devices = vec![
        gpu(3, 24, DeviceKind::Discrete),
        gpu(1, 24, DeviceKind::Discrete),
        gpu(2, 16, DeviceKind::Discrete),
    ];
    assert_eq!(
        require_ok(select_device(&devices, DeviceSelection::Automatic)).id(),
        DeviceId::new(ROCM_BACKEND, 1)
    );
}

#[test]
fn automatic_selection_supports_integrated_only_hosts() {
    let devices = vec![
        gpu(4, 4, DeviceKind::Integrated),
        gpu(2, 8, DeviceKind::Integrated),
    ];
    assert_eq!(
        require_ok(select_device(&devices, DeviceSelection::Automatic)).id(),
        DeviceId::new(ROCM_BACKEND, 2)
    );
}

#[test]
fn exact_selection_uses_backend_and_ordinal_on_a_mixed_list() {
    let devices = vec![
        device(atlas_backend_cpu::CPU_BACKEND, 0, 0, DeviceKind::Cpu),
        gpu(0, 24, DeviceKind::Discrete),
    ];
    let selected = require_ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(ROCM_BACKEND, 0)),
    ));

    assert_eq!(selected.backend(), ROCM_BACKEND);
    assert_eq!(selected.ordinal(), 0);
}

#[test]
fn exact_selection_rejects_an_unknown_device_identity() {
    let id = DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0);
    let result = select_device(
        &[gpu(0, 24, DeviceKind::Discrete)],
        DeviceSelection::Exact(id),
    );
    assert!(matches!(
        result,
        Err(BackendError::DeviceNotFound { id: missing }) if missing == id
    ));
}

#[test]
fn automatic_selection_rejects_an_empty_device_list() {
    let result = select_device(&[], DeviceSelection::Automatic);
    assert!(matches!(result, Err(BackendError::NoDevices)));
}

#[test]
fn cpu_discovery_reports_a_distinct_cpu_device_kind() {
    let discovery = CpuBackend::new();
    let devices = require_ok(discovery.enumerate_devices());
    assert_eq!(devices.len(), 1);
    assert_eq!(
        devices[0].id(),
        DeviceId::new(atlas_backend_cpu::CPU_BACKEND, 0)
    );
    assert_eq!(devices[0].kind(), DeviceKind::Cpu);
}
