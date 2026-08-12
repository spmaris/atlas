use crate::{BackendError, BackendKind, DeviceInfo};

pub trait DeviceDiscovery {
    fn backend_kind(&self) -> BackendKind;
    fn enumerate_devices(&self) -> Result<Vec<DeviceInfo>, BackendError>;
}
