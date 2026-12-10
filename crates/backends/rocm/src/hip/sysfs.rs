//! Video memory that all processes hold, as the amdgpu driver reports it in sysfs.
//! `hipMemGetInfo` only subtracts this process's own allocations, so it cannot see
//! the desktop's share.

use std::path::Path;

pub(crate) const PCI_DEVICES_ROOT: &str = "/sys/bus/pci/devices";

pub(crate) fn vram_used_bytes(root: &Path, pci_address: &str) -> Option<u64> {
    // The address becomes a path component: accept hexadecimal digits, ':' and '.' only.
    let plain = !pci_address.is_empty()
        && pci_address
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.');
    if !plain {
        return None;
    }
    let path = root
        .join(pci_address.to_ascii_lowercase())
        .join("mem_info_vram_used");
    match std::fs::read_to_string(path) {
        Ok(text) => text.trim().parse::<u64>().ok(),
        Err(_) => None,
    }
}
