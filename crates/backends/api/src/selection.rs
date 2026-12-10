use crate::{BackendError, DeviceInfo, DeviceKind, DeviceSelection};

pub fn select_device(
    devices: &[DeviceInfo],
    selection: DeviceSelection,
) -> Result<DeviceInfo, BackendError> {
    match selection {
        DeviceSelection::Exact(id) => {
            for device in devices {
                if device.id() == id {
                    return Ok(device.clone());
                }
            }
            Err(BackendError::DeviceNotFound { id })
        }
        DeviceSelection::Automatic => {
            let mut best: Option<&DeviceInfo> = None;
            for candidate in devices {
                best = match best {
                    None => Some(candidate),
                    Some(current) if preferred(candidate, current) => Some(candidate),
                    Some(current) => Some(current),
                };
            }
            match best {
                Some(device) => Ok(device.clone()),
                None => Err(BackendError::NoDevices),
            }
        }
    }
}

fn preferred(candidate: &DeviceInfo, current: &DeviceInfo) -> bool {
    let candidate_rank = kind_rank(candidate.kind());
    let current_rank = kind_rank(current.kind());
    if candidate_rank != current_rank {
        return candidate_rank > current_rank;
    }
    if candidate.total_memory() != current.total_memory() {
        return candidate.total_memory() > current.total_memory();
    }
    if candidate.ordinal() != current.ordinal() {
        return candidate.ordinal() < current.ordinal();
    }
    candidate.backend() < current.backend()
}

const fn kind_rank(kind: DeviceKind) -> u8 {
    match kind {
        DeviceKind::Cpu => 0,
        DeviceKind::Integrated => 1,
        DeviceKind::Discrete => 2,
    }
}
