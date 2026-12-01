use atlas_backend::{BackendError, BackendKind, DeviceDiscovery, DeviceId, DeviceInfo, DeviceKind};

pub struct CpuBackend;

impl CpuBackend {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl DeviceDiscovery for CpuBackend {
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn enumerate_devices(&self) -> Result<Vec<DeviceInfo>, BackendError> {
        Ok(vec![DeviceInfo::new(
            DeviceId::new(BackendKind::Cpu, 0),
            "Atlas CPU reference".to_owned(),
            None,
            0,
            DeviceKind::Cpu,
        )])
    }
}
