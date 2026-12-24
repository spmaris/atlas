use atlas_backend::{
    BackendError, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend,
    DeviceMemoryOperation, EmbeddingExecutionBackend, EmbeddingExecutionOperation,
    Qwen4RowsBackend,
};
use atlas_backend_cpu::{ReferenceDeviceMemory, ReferenceFaultPlan};
use atlas_core::{StoredDType, TokenId};

use atlas_testkit::ok as require_ok;

fn allocate_with_bytes(
    backend: &mut ReferenceDeviceMemory,
    bytes: &[u8],
) -> atlas_backend_cpu::ReferenceAllocation {
    let byte_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    let mut allocation = require_ok(backend.allocate_device_bytes(byte_len));
    require_ok(backend.populate_device_allocation_from_host(&mut allocation, 0, bytes));
    allocation
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn reference_embedding_converts_little_endian_bf16_to_exact_f32_bytes() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(64);
    let source: Vec<u8> = [0x3f80_u16, 0xc020, 0x7fc1, 0x0001]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let weights = allocate_with_bytes(&mut backend, &source);
    let mut output = require_ok(backend.allocate_device_bytes(8));

    require_ok(backend.execute_embedding_to_f32(
        require_ok(DeviceAllocationView::new(&weights, 0, 8)),
        &[2, 2],
        StoredDType::Bf16,
        TokenId::new(1),
        require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
    ));

    assert_eq!(
        require_ok(backend.read_allocation_bytes(&output, 0, 8)),
        [
            f32::from_bits(0x7fc1_0000).to_le_bytes(),
            f32::from_bits(0x0001_0000).to_le_bytes(),
        ]
        .concat()
    );
}

#[test]
fn reference_embedding_rows_write_every_copy_and_refuse_a_short_input() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
    let rows = allocate_with_bytes(&mut backend, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let mut first = require_ok(backend.allocate_device_bytes(16));
    let mut second = require_ok(backend.allocate_device_bytes(16));
    {
        let mut outputs = [
            require_ok(DeviceAllocationViewMut::new(&mut first, 0, 16)),
            require_ok(DeviceAllocationViewMut::new(&mut second, 0, 16)),
        ];
        let short = require_ok(DeviceAllocationView::new(&rows, 0, 12));
        assert!(matches!(
            backend.execute_embedding_to_f32_rows(short, 2, StoredDType::F32, 2, &mut outputs),
            Err(BackendError::EmbeddingInputByteLengthMismatch {
                expected: 16,
                actual: 12,
            })
        ));
        require_ok(backend.execute_embedding_to_f32_rows(
            require_ok(DeviceAllocationView::new(&rows, 0, 16)),
            2,
            StoredDType::F32,
            2,
            &mut outputs,
        ));
    }
    assert_eq!(
        require_ok(backend.read_allocation_bytes(&first, 0, 16)),
        f32_bytes(&[1.0, 2.0, 1.0, 2.0])
    );
    assert_eq!(
        require_ok(backend.read_allocation_bytes(&second, 0, 16)),
        f32_bytes(&[3.0, 4.0, 3.0, 4.0])
    );
}

#[test]
fn reference_embedding_rejects_invalid_geometry_before_writing_output() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
    let weights = allocate_with_bytes(&mut backend, &[7; 24]);
    let short_weights = allocate_with_bytes(&mut backend, &[8; 20]);
    let mut output = allocate_with_bytes(&mut backend, &[0xaa; 8]);
    let mut short_output = allocate_with_bytes(&mut backend, &[0xbb; 4]);

    let cases = [
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 24)),
            &[6],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 24)),
            &[3, 2],
            StoredDType::U8,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 24)),
            &[3, 2],
            StoredDType::F32,
            TokenId::new(3),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 24)),
            &[u64::MAX, u64::MAX],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&short_weights, 0, 20)),
            &[3, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 24)),
            &[3, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut short_output, 0, 4)),
        ),
    ];

    assert!(matches!(
        cases[0],
        Err(BackendError::EmbeddingRankMismatch { actual: 1 })
    ));
    assert!(matches!(
        cases[1],
        Err(BackendError::UnsupportedEmbeddingDType { .. })
    ));
    assert!(matches!(
        cases[2],
        Err(BackendError::EmbeddingTokenOutOfBounds { .. })
    ));
    assert!(matches!(
        cases[3],
        Err(BackendError::EmbeddingGeometryOverflow)
    ));
    assert!(matches!(
        cases[4],
        Err(BackendError::EmbeddingInputByteLengthMismatch {
            expected: 24,
            actual: 20,
        })
    ));
    assert!(matches!(
        cases[5],
        Err(BackendError::EmbeddingOutputByteLengthMismatch {
            expected: 8,
            actual: 4,
        })
    ));
    assert_eq!(
        require_ok(backend.read_allocation_bytes(&output, 0, 8)),
        vec![0xaa; 8]
    );
    assert_eq!(
        require_ok(backend.read_allocation_bytes(&short_output, 0, 4)),
        vec![0xbb; 4]
    );
}

#[test]
fn checked_views_reject_oob_and_released_allocations() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(16);
    let mut allocation = require_ok(backend.allocate_device_bytes(8));
    assert!(matches!(
        DeviceAllocationView::new(&allocation, 4, 5),
        Err(BackendError::DeviceSpanOutOfBounds { .. })
    ));
    require_ok(backend.release_device_allocation(&mut allocation));
    assert!(matches!(
        DeviceAllocationView::new(&allocation, 0, 0),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
}

#[test]
fn reference_embedding_rejects_an_allocation_from_another_device() {
    let mut first = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(0, 64);
    let mut second = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 64);
    let weights = allocate_with_bytes(&mut second, &[0; 8]);
    let mut output = require_ok(first.allocate_device_bytes(8));

    assert!(matches!(
        first.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 8)),
            &[1, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        Err(BackendError::AllocationDeviceMismatch { .. })
    ));
}

#[test]
fn reference_embedding_faults_are_precise_and_wait_faults_are_generic_memory_faults() {
    let faults = ReferenceFaultPlan::new()
        .fail_execute_embedding_on_call(1)
        .fail_wait_on_call(1);
    let mut backend = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(64, faults);
    let probe = backend.probe();
    let weights = allocate_with_bytes(&mut backend, &[0; 8]);
    let mut output = require_ok(backend.allocate_device_bytes(8));

    assert!(matches!(
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 8)),
            &[1, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        Err(BackendError::ReferenceEmbeddingFault {
            operation: EmbeddingExecutionOperation::Execute,
            call: 1,
        })
    ));
    assert!(matches!(
        backend.wait(),
        Err(BackendError::ReferenceMemoryFault {
            operation: DeviceMemoryOperation::Synchronize,
            call: 1,
        })
    ));
    assert_eq!(
        require_ok(probe.operations())
            .into_iter()
            .filter(|operation| matches!(operation, DeviceMemoryOperation::Synchronize))
            .count(),
        1
    );
}

#[test]
fn reference_embedding_gathers_exact_first_and_last_f32_rows() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
    let weights_bytes = f32_bytes(&[1.0, -2.0, 3.5, 4.0, 5.25, -6.5]);
    let mut weights = require_ok(backend.allocate_device_bytes(24));
    require_ok(backend.populate_device_allocation_from_host(&mut weights, 0, &weights_bytes));

    for (token, expected) in [(0, vec![1.0, -2.0]), (2, vec![5.25, -6.5])] {
        let mut output = require_ok(backend.allocate_device_bytes(8));
        let input_view = require_ok(DeviceAllocationView::new(&weights, 0, 24));
        let output_view = require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8));
        require_ok(backend.execute_embedding_to_f32(
            input_view,
            &[3, 2],
            StoredDType::F32,
            TokenId::new(token),
            output_view,
        ));
        require_ok(backend.wait());

        assert_eq!(
            require_ok(backend.read_allocation_bytes(&output, 0, 8)),
            f32_bytes(&expected)
        );
        require_ok(backend.release_device_allocation(&mut output));
    }
    require_ok(backend.release_device_allocation(&mut weights));
}

#[test]
fn embedding_geometry_rejects_zero_dimensions_and_misaligned_spans() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
    let weights = allocate_with_bytes(&mut backend, &[0; 32]);
    let mut output = allocate_with_bytes(&mut backend, &[0xaa; 16]);

    assert!(matches!(
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 0)),
            &[0, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        Err(BackendError::EmbeddingZeroDimension {
            dimension: "vocabulary",
        })
    ));
    assert!(matches!(
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 0, 0)),
            &[2, 0],
            StoredDType::Bf16,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 0)),
        ),
        Err(BackendError::EmbeddingZeroDimension {
            dimension: "hidden_size",
        })
    ));
    assert!(matches!(
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 1, 16)),
            &[2, 2],
            StoredDType::F32,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 0, 8)),
        ),
        Err(BackendError::EmbeddingSpanMisaligned {
            span: "weights",
            offset: 1,
            alignment: 4,
        })
    ));
    assert!(matches!(
        backend.execute_embedding_to_f32(
            require_ok(DeviceAllocationView::new(&weights, 2, 8)),
            &[2, 2],
            StoredDType::Bf16,
            TokenId::new(0),
            require_ok(DeviceAllocationViewMut::new(&mut output, 2, 8)),
        ),
        Err(BackendError::EmbeddingSpanMisaligned {
            span: "output",
            offset: 2,
            alignment: 4,
        })
    ));
}

#[test]
fn embedding_geometry_accepts_aligned_nonzero_spans() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(128);
    let source = [vec![0xcc; 4], f32_bytes(&[1.0, 2.0, 3.0, 4.0])].concat();
    let weights = allocate_with_bytes(&mut backend, &source);
    let mut output = allocate_with_bytes(&mut backend, &[0xdd; 12]);

    require_ok(backend.execute_embedding_to_f32(
        require_ok(DeviceAllocationView::new(&weights, 4, 16)),
        &[2, 2],
        StoredDType::F32,
        TokenId::new(1),
        require_ok(DeviceAllocationViewMut::new(&mut output, 4, 8)),
    ));

    assert_eq!(
        require_ok(backend.read_allocation_bytes(&output, 4, 8)),
        f32_bytes(&[3.0, 4.0])
    );
}
