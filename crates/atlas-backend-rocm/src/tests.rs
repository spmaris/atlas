use super::{RawRocmDeviceV1, convert_raw_rocm_device};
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
