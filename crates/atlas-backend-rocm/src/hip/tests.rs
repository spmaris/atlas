use super::{RawRocmDeviceV1, convert_raw_rocm_device, sysfs::vram_used_bytes};
use atlas_backend::BackendError;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn raw_rocm_device_preserves_gfx_architecture_and_integrated_flag() {
    let mut raw = RawRocmDeviceV1::empty();
    raw.ordinal = 1;
    raw.total_memory = 24 * GIB;
    copy_text(&mut raw.name, "AMD Radeon RX 7900 XTX");
    copy_text(&mut raw.architecture, "gfx1100");
    let device = require_ok(convert_raw_rocm_device(raw));

    assert_eq!(device.architecture(), Some("gfx1100"));
    assert!(!device.is_integrated());
    assert_eq!(device.ordinal(), 1);
}

fn copy_text(destination: &mut [std::os::raw::c_char; 256], source: &str) {
    for (target, byte) in destination.iter_mut().zip(source.bytes()) {
        *target = byte as std::os::raw::c_char;
    }
}

fn require_ok<T>(result: Result<T, BackendError>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn sysfs_root(name: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("atlas-rocm-sysfs-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    match std::fs::create_dir_all(root.join("0000:03:00.0")) {
        Ok(()) => root,
        Err(error) => panic!("temporary directory: {error}"),
    }
}

fn write_used(root: &std::path::Path, text: &str) {
    if let Err(error) = std::fs::write(root.join("0000:03:00.0/mem_info_vram_used"), text) {
        panic!("write: {error}");
    }
}

#[test]
fn vram_used_is_read_with_and_without_trailing_newline() {
    let root = sysfs_root("present");
    write_used(&root, "1503238553\n");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), Some(1_503_238_553));
    write_used(&root, "42");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), Some(42));
    assert_eq!(
        vram_used_bytes(&root, "0000:03:00.0".to_uppercase().as_str()),
        Some(42)
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn vram_used_is_none_for_missing_file_garbage_and_odd_addresses() {
    let root = sysfs_root("absent");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), None);
    assert_eq!(vram_used_bytes(&root, "0000:04:00.0"), None);
    write_used(&root, "lots of memory\n");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), None);
    write_used(&root, "");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), None);
    write_used(&root, "-5\n");
    assert_eq!(vram_used_bytes(&root, "0000:03:00.0"), None);
    assert_eq!(vram_used_bytes(&root, ""), None);
    assert_eq!(vram_used_bytes(&root, "../0000:03:00.0"), None);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn raw_device_without_pci_address_has_unknown_used_memory() {
    let raw = RawRocmDeviceV1::empty();
    assert_eq!(require_ok(convert_raw_rocm_device(raw)).used_memory(), None);
}
