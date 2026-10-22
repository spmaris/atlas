use atlas_backends::{DeviceMemoryBackend, ReferenceAllocation, ReferenceDeviceMemory};
pub fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{e:?}"),
    }
}
pub fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
pub fn allocation(b: &mut ReferenceDeviceMemory, v: &[u8]) -> ReferenceAllocation {
    let mut a = ok(b.allocate_device_bytes(v.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, v));
    a
}
