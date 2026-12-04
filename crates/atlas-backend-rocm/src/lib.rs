#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

pub const ROCM_BACKEND: atlas_backend::BackendKind = atlas_backend::BackendKind::new("rocm");

#[cfg(feature = "rocm")]
mod ffi;
#[cfg(feature = "rocm")]
mod memory;
#[cfg(feature = "rocm")]
mod sysfs;

#[cfg(feature = "rocm")]
pub use memory::{RocmAllocation, RocmDeviceMemory};

#[cfg(feature = "rocm")]
use std::os::raw::c_char;
#[cfg(feature = "rocm")]
use std::path::Path;

#[cfg(feature = "rocm")]
use atlas_backend::{BackendError, BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceKind};
#[cfg(feature = "rocm")]
use ffi::{
    ABI_VERSION, PCI_ADDRESS_CAPACITY, RawRocmDeviceV1, TEXT_CAPACITY, atlas_hip_device_count_v1,
    atlas_hip_device_info_v1, atlas_hip_error_details_v1,
};

#[cfg(feature = "rocm")]
pub struct RocmBackend;
#[cfg(feature = "rocm")]
impl RocmBackend {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}
#[cfg(feature = "rocm")]
impl Default for RocmBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "rocm")]
impl DeviceDiscovery for RocmBackend {
    fn backend_kind(&self) -> BackendKind {
        ROCM_BACKEND
    }
    fn enumerate_devices(&self) -> Result<Vec<DeviceInfo>, BackendError> {
        let mut count = 0_u32;
        // SAFETY: `count` is a valid, uniquely borrowed out-pointer for the duration of this call.
        let status = unsafe { atlas_hip_device_count_v1(&mut count) };
        if status != 0 {
            return Err(hip_status("hipGetDeviceCount", status));
        }
        let capacity: usize = match count.try_into() {
            Ok(value) => value,
            Err(_) => return Err(BackendError::DeviceCountOverflow),
        };
        let mut devices = Vec::with_capacity(capacity);
        for ordinal in 0..count {
            let mut raw = RawRocmDeviceV1::empty();
            // SAFETY: `raw` has the required ABI version/size and is a valid unique out-pointer.
            let status = unsafe { atlas_hip_device_info_v1(ordinal, &mut raw) };
            if status != 0 {
                return Err(hip_status("hipGetDeviceProperties", status));
            }
            let device = match convert_raw_rocm_device(raw) {
                Ok(value) => value,
                Err(error) => return Err(error),
            };
            devices.push(device);
        }
        Ok(devices)
    }
}

#[cfg(feature = "rocm")]
fn hip_status(operation: &'static str, status: i32) -> BackendError {
    let (name, message) = hip_error_text(status);
    BackendError::HipStatus {
        operation,
        status,
        name,
        message,
    }
}

#[cfg(feature = "rocm")]
pub(crate) fn hip_error_text(status: i32) -> (String, String) {
    let mut name = [0 as c_char; TEXT_CAPACITY];
    let mut message = [0 as c_char; TEXT_CAPACITY];
    let capacity: u32 = match TEXT_CAPACITY.try_into() {
        Ok(value) => value,
        Err(_) => {
            return (
                format!("HIP status {status}"),
                "error detail buffer capacity overflowed".to_owned(),
            );
        }
    };
    // SAFETY: both output arrays are uniquely borrowed, writable for `capacity` bytes, and the
    // bridge guarantees bounded NUL termination on success.
    let lookup = unsafe {
        atlas_hip_error_details_v1(
            status,
            name.as_mut_ptr(),
            capacity,
            message.as_mut_ptr(),
            capacity,
        )
    };
    if lookup != 0 {
        return (
            format!("HIP status {status}"),
            format!("HIP error detail lookup failed with status {lookup}"),
        );
    }
    let name = match decode_text(&name, "error name") {
        Ok(value) => value,
        Err(_) => format!("HIP status {status}"),
    };
    let message = match decode_text(&message, "error message") {
        Ok(value) => value,
        Err(_) => "HIP returned invalid error text".to_owned(),
    };
    (name, message)
}

#[cfg(feature = "rocm")]
pub(crate) fn convert_raw_rocm_device(raw: RawRocmDeviceV1) -> Result<DeviceInfo, BackendError> {
    if raw.abi_version != ABI_VERSION {
        return Err(BackendError::AbiMismatch {
            expected: ABI_VERSION,
            actual: raw.abi_version,
        });
    }
    let name = match decode_text(&raw.name, "name") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let architecture = match decode_text(&raw.architecture, "architecture") {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let used_memory = match decode_pci_address(&raw.pci_address) {
        Some(address) => sysfs::vram_used_bytes(Path::new(sysfs::PCI_DEVICES_ROOT), &address),
        None => None,
    };
    Ok(DeviceInfo::new(
        DeviceId::new(ROCM_BACKEND, raw.ordinal),
        name,
        Some(architecture),
        raw.total_memory,
        if raw.integrated == 0 {
            DeviceKind::Discrete
        } else {
            DeviceKind::Integrated
        },
    )
    .with_used_memory(used_memory))
}

#[cfg(feature = "rocm")]
fn decode_pci_address(value: &[c_char; PCI_ADDRESS_CAPACITY]) -> Option<String> {
    let end = match value.iter().position(|byte| *byte == 0) {
        Some(value) => value,
        None => PCI_ADDRESS_CAPACITY,
    };
    if end == 0 {
        return None;
    }
    let bytes: Vec<u8> = value[..end].iter().map(|byte| *byte as u8).collect();
    String::from_utf8(bytes).ok()
}

#[cfg(feature = "rocm")]
fn decode_text(
    value: &[c_char; TEXT_CAPACITY],
    field: &'static str,
) -> Result<String, BackendError> {
    let end = match value.iter().position(|byte| *byte == 0) {
        Some(value) => value,
        None => TEXT_CAPACITY,
    };
    let bytes: Vec<u8> = value[..end].iter().map(|byte| *byte as u8).collect();
    match String::from_utf8(bytes) {
        Ok(text) => Ok(text),
        Err(_) => Err(BackendError::InvalidDeviceText { field }),
    }
}

#[cfg(all(test, feature = "rocm"))]
#[cfg(feature = "rocm")]
mod tests;
