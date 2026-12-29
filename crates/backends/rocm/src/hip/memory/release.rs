use super::{BackendError, DeviceMemoryOperation, HostRows, RocmResource, bind_device};
use crate::{
    hip::ffi::{atlas_hip_host_release_v1, atlas_hip_release_v1, atlas_hip_synchronize_v1},
    hip_error_text,
};

pub(super) enum ReleaseFailure<Owner = RocmResource> {
    /// Binding the device failed, or for host rows the wait before the free, so
    /// no free ran. The owner is handed back still live and still owned, and may
    /// be released later.
    NotAttempted(Owner, BackendError),
    /// `hipFree` or `hipHostFree` ran and failed. HIP documents no pointer state after a failed
    /// `hipFree`: depending on where it failed, nothing, part or all of the
    /// allocation may already be gone. Freeing it again could free memory HIP
    /// has since handed to another allocation, so the resource was consumed
    /// and its device memory is deliberately leaked.
    Leaked(BackendError),
}

const RELEASE_LEAK_NOTE: &str = "HIP leaves the pointer in an undefined state after a failed \
    hipFree, so the device allocation was leaked rather than freed a second time";

/// Taking the resource by value makes a second `hipFree` of the same pointer
/// unrepresentable: once the free has been attempted, successfully or not, no
/// owner of the pointer is left.
pub(super) fn release_resource(resource: RocmResource) -> Result<(), ReleaseFailure> {
    match bind_device(resource.ordinal) {
        Ok(()) => {}
        Err(error) => return Err(ReleaseFailure::NotAttempted(resource, error)),
    }
    // SAFETY: `resource.pointer` came from `atlas_hip_allocate_v1`, which
    // returns only non-null pointers, and `RocmResource` is neither cloneable
    // nor copyable, so this is the single owner of that pointer. The resource
    // was moved into this call and is dropped (it has no `Drop`) whatever
    // `hipFree` returns, so this is the only time the pointer reaches
    // `hipFree`. `hipFree` performs an implicit device synchronize and every
    // launch and copy uses the null stream, so kernels already queued against
    // the allocation finish first: this is how the backend meets the
    // release-waits requirement of `release_device_allocation`.
    let status = unsafe { atlas_hip_release_v1(resource.pointer) };
    if status != 0 {
        let (name, message) = hip_error_text(status);
        return Err(ReleaseFailure::Leaked(BackendError::HipMemoryStatus {
            operation: DeviceMemoryOperation::Release,
            status,
            name,
            message: format!("{message}; {RELEASE_LEAK_NOTE}"),
        }));
    }
    Ok(())
}

/// `release_resource` for pinned host rows.
pub(super) fn release_host_rows(rows: HostRows) -> Result<(), ReleaseFailure<HostRows>> {
    match bind_device(rows.ordinal) {
        Ok(()) => {}
        Err(error) => return Err(ReleaseFailure::NotAttempted(rows, error)),
    }
    // SAFETY: takes no arguments and only waits for all work of the bound device.
    let status = unsafe { atlas_hip_synchronize_v1() };
    if status != 0 {
        // Launched kernels may still use the rows, so they stay allocated.
        let (name, message) = hip_error_text(status);
        return Err(ReleaseFailure::NotAttempted(
            rows,
            BackendError::HipMemoryStatus {
                operation: DeviceMemoryOperation::Release,
                status,
                name,
                message,
            },
        ));
    }
    // SAFETY: `rows.pointer` came from `atlas_hip_host_rows_allocate_v1`, which
    // returns only non-null `hipHostMalloc` pointers. `HostRows` is neither
    // cloneable nor copyable and was moved into this call, so this is the only
    // time the pointer reaches `hipHostFree`. The synchronize above proved that
    // no launched work still uses it.
    let status = unsafe { atlas_hip_host_release_v1(rows.pointer) };
    if status != 0 {
        let (name, message) = hip_error_text(status);
        return Err(ReleaseFailure::Leaked(BackendError::HipMemoryStatus {
            operation: DeviceMemoryOperation::Release,
            status,
            name,
            message: format!("{message}; the pinned host rows were leaked"),
        }));
    }
    Ok(())
}
