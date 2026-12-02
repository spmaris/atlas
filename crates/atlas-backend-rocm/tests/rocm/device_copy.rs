use atlas_backend::*;
use atlas_backend_rocm::*;
use atlas_testkit::ok;

fn pattern(count: usize, seed: u8) -> Vec<u8> {
    (0..count)
        .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
        .collect()
}

#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_device_copy_is_bit_exact_with_offsets() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    let mut gpu = ok(RocmDeviceMemory::open(device));
    // (source length, destination length, source offset, destination offset, bytes).
    for (source_len, destination_len, from, to, count) in [
        (16_u64, 16_u64, 0_u64, 0_u64, 16_u64),
        (64, 100, 7, 33, 21),
        (1, 1, 0, 0, 1),
        (4096, 4096 + 13, 5, 13, 4000),
        (1 << 20, (1 << 20) + 3, 1, 3, (1 << 20) - 1),
    ] {
        let data = pattern(source_len as usize, 11);
        let mut source = ok(gpu.allocate_device_bytes(source_len));
        ok(gpu.populate_device_allocation_from_host(&mut source, 0, &data));
        let mut destination = ok(gpu.allocate_device_bytes(destination_len));
        ok(gpu.populate_device_allocation_from_host(
            &mut destination,
            0,
            &vec![0xaa; destination_len as usize],
        ));
        ok(gpu.synchronize_device_transfers());
        ok(gpu.execute_device_copy(
            ok(DeviceAllocationView::new(&source, from, count)),
            ok(DeviceAllocationViewMut::new(&mut destination, to, count)),
        ));
        ok(gpu.synchronize_device_copy());
        let mut expected = vec![0xaa_u8; destination_len as usize];
        expected[to as usize..(to + count) as usize]
            .copy_from_slice(&data[from as usize..(from + count) as usize]);
        assert_eq!(
            ok(gpu.read_allocation_bytes(&destination, 0, destination_len)),
            expected,
            "{source_len} {destination_len} {from} {to} {count}"
        );
        assert_eq!(
            ok(gpu.read_allocation_bytes(&source, 0, source_len)),
            data,
            "the source is unchanged"
        );
    }
}
