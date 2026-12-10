#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
/// The name is the stable lower-case identifier used in diagnostics and CLI
/// output. Ordering is by name and is the last tie-break of device selection.
pub struct BackendKind(&'static str);

impl BackendKind {
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self(name)
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct DeviceId {
    backend: BackendKind,
    ordinal: u32,
}

impl DeviceId {
    #[must_use]
    pub const fn new(backend: BackendKind, ordinal: u32) -> Self {
        Self { backend, ordinal }
    }

    #[must_use]
    pub const fn backend(self) -> BackendKind {
        self.backend
    }

    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self.ordinal
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceKind {
    Cpu,
    Integrated,
    Discrete,
}

impl DeviceKind {
    #[must_use]
    pub const fn memory_model(self) -> MemoryModel {
        match self {
            Self::Discrete => MemoryModel::Split,
            Self::Cpu | Self::Integrated => MemoryModel::Unified,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryModel {
    Split,
    Unified,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeviceInfo {
    id: DeviceId,
    name: String,
    architecture: Option<String>,
    total_memory: u64,
    used_memory: Option<u64>,
    kind: DeviceKind,
}

impl DeviceInfo {
    #[must_use]
    pub const fn new(
        id: DeviceId,
        name: String,
        architecture: Option<String>,
        total_memory: u64,
        kind: DeviceKind,
    ) -> Self {
        Self {
            id,
            name,
            architecture,
            total_memory,
            used_memory: None,
            kind,
        }
    }
    #[must_use]
    pub const fn with_used_memory(mut self, used_memory: Option<u64>) -> Self {
        self.used_memory = used_memory;
        self
    }
    #[must_use]
    pub const fn id(&self) -> DeviceId {
        self.id
    }
    #[must_use]
    pub const fn backend(&self) -> BackendKind {
        self.id.backend()
    }
    #[must_use]
    pub const fn ordinal(&self) -> u32 {
        self.id.ordinal()
    }
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }
    #[must_use]
    pub fn architecture(&self) -> Option<&str> {
        self.architecture.as_deref()
    }
    #[must_use]
    pub const fn total_memory(&self) -> u64 {
        self.total_memory
    }
    /// Bytes in use by all processes when the device was enumerated, or `None` when the
    /// backend cannot tell. Memory taken later is not tracked.
    #[must_use]
    pub const fn used_memory(&self) -> Option<u64> {
        self.used_memory
    }
    #[must_use]
    pub const fn kind(&self) -> DeviceKind {
        self.kind
    }
    #[must_use]
    pub const fn is_integrated(&self) -> bool {
        matches!(self.kind, DeviceKind::Integrated)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceSelection {
    Automatic,
    Exact(DeviceId),
}

#[cfg(test)]
mod tests {
    use super::{DeviceKind, MemoryModel};

    #[test]
    fn only_discrete_devices_have_split_memory() {
        assert_eq!(DeviceKind::Discrete.memory_model(), MemoryModel::Split);
        assert_eq!(DeviceKind::Integrated.memory_model(), MemoryModel::Unified);
        assert_eq!(DeviceKind::Cpu.memory_model(), MemoryModel::Unified);
    }
}
