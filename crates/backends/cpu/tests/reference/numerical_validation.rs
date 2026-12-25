use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;
fn execute(
    b: &mut ReferenceDeviceMemory,
    p: NumericalPrimitive,
    inputs: [DeviceAllocationView<'_, ReferenceAllocation>; 3],
    output: DeviceAllocationViewMut<'_, ReferenceAllocation>,
) -> Result<(), BackendError> {
    let [a, c, d] = inputs;
    match p {
        NumericalPrimitive::PackedF4
        | NumericalPrimitive::BlockScaledFp8Linear
        | NumericalPrimitive::HyperConnectionCoefficients
        | NumericalPrimitive::HyperConnectionMix
        | NumericalPrimitive::HyperConnectionPost
        | NumericalPrimitive::HyperConnectionHead
        | NumericalPrimitive::UnweightedRmsNormalization
        | NumericalPrimitive::TailRotary
        | NumericalPrimitive::SinkAttention
        | NumericalPrimitive::ActivationQuantization
        | NumericalPrimitive::KvFakeQuantization
        | NumericalPrimitive::Bf16Rounding
        | NumericalPrimitive::PrefixAttention
        | NumericalPrimitive::CompressorPool
        | NumericalPrimitive::DeviceCopy
        | NumericalPrimitive::OverlappedCompressorPool
        | NumericalPrimitive::HadamardFp4
        | NumericalPrimitive::EngramGate
        | NumericalPrimitive::IndexerScore
        | NumericalPrimitive::RowGather
        | NumericalPrimitive::GatedProduct
        | NumericalPrimitive::SequentialLinear
        | NumericalPrimitive::LowRankHyperConnection
        | NumericalPrimitive::GatedDeltaNet
        | NumericalPrimitive::GroupedAttention
        | NumericalPrimitive::NgramEmbedding
        | NumericalPrimitive::BlockScaledE2m1Linear
        | NumericalPrimitive::PackedRoutedExperts
        | NumericalPrimitive::RoundedElementwise => {
            panic!("packed, block-scaled and hyper-connection spans have their own geometry probes")
        }
        NumericalPrimitive::RmsNormalization => {
            b.execute_rms_normalization(a, c, 4, StoredDType::F32, 3., output)
        }
        NumericalPrimitive::Rotary => {
            b.execute_rotary(a, ok(RotaryParameters::new(1, 4, 2, 10000., 0)), output)
        }
        NumericalPrimitive::SingleTokenAttention => {
            b.execute_single_token_attention(a, c, d, 2, 2, output)
        }
        NumericalPrimitive::Residual => b.execute_residual_add(a, c, 4, output),
        NumericalPrimitive::Silu => b.execute_silu(a, 4, 0., output),
        NumericalPrimitive::Multiply => b.execute_multiply(a, c, 4, 0., output),
        NumericalPrimitive::Scale => b.execute_scale(a, 4, 2., output),
    }
}
const PRIMITIVES: [NumericalPrimitive; 7] = [
    NumericalPrimitive::RmsNormalization,
    NumericalPrimitive::Rotary,
    NumericalPrimitive::SingleTokenAttention,
    NumericalPrimitive::Residual,
    NumericalPrimitive::Silu,
    NumericalPrimitive::Multiply,
    NumericalPrimitive::Scale,
];
fn count(p: NumericalPrimitive) -> usize {
    match p {
        NumericalPrimitive::Rotary | NumericalPrimitive::Silu | NumericalPrimitive::Scale => 1,
        NumericalPrimitive::SingleTokenAttention => 3,
        _ => 2,
    }
}
#[test]
fn every_foreign_device_operand_is_rejected_before_backend_work() {
    for p in PRIMITIVES {
        for foreign in 0..=count(p) {
            let mut b = ReferenceDeviceMemory::new();
            let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
            let mut inputs = vec![];
            for i in 0..3 {
                inputs.push(allocation(
                    if i == foreign { &mut other } else { &mut b },
                    &bytes(&[1.; 4]),
                ));
            }
            let mut output = allocation(
                if foreign == count(p) {
                    &mut other
                } else {
                    &mut b
                },
                &[0xaa; 16],
            );
            let before = ok(b.probe().timeline()).len();
            let views = std::array::from_fn(|i| ok(DeviceAllocationView::new(&inputs[i], 0, 16)));
            assert!(
                matches!(
                    execute(
                        &mut b,
                        p,
                        views,
                        ok(DeviceAllocationViewMut::new(&mut output, 0, 16))
                    ),
                    Err(BackendError::AllocationDeviceMismatch { .. })
                ),
                "{p:?} operand {foreign}"
            );
            assert_eq!(ok(b.probe().timeline()).len(), before);
            let reader = if foreign == count(p) { &other } else { &b };
            assert_eq!(ok(reader.read_allocation_bytes(&output, 0, 16)), [0xaa; 16]);
        }
    }
}
#[test]
fn aligned_nonzero_spans_preserve_guards_and_all_input_bytes() {
    for p in PRIMITIVES {
        let mut b = ReferenceDeviceMemory::new();
        let values = [
            bytes(&[1.; 4]),
            bytes(&[2., 4., 6., 8.]),
            bytes(&[3., 4., 5., 6.]),
        ];
        let buffers: Vec<_> = values
            .iter()
            .map(|v| {
                let mut data = vec![0xaa; 4];
                data.extend(v);
                data.extend([0xaa; 4]);
                allocation(&mut b, &data)
            })
            .collect();
        let mut output = allocation(&mut b, &[0xbb; 24]);
        let views = std::array::from_fn(|i| ok(DeviceAllocationView::new(&buffers[i], 4, 16)));
        ok(execute(
            &mut b,
            p,
            views,
            ok(DeviceAllocationViewMut::new(&mut output, 4, 16)),
        ));
        let actual = ok(b.read_allocation_bytes(&output, 0, 24));
        assert_eq!(&actual[..4], [0xbb; 4]);
        assert_eq!(&actual[20..], [0xbb; 4]);
        let expected = match p {
            NumericalPrimitive::PackedF4
            | NumericalPrimitive::BlockScaledFp8Linear
            | NumericalPrimitive::HyperConnectionCoefficients
            | NumericalPrimitive::HyperConnectionMix
            | NumericalPrimitive::HyperConnectionPost
            | NumericalPrimitive::HyperConnectionHead
            | NumericalPrimitive::UnweightedRmsNormalization
            | NumericalPrimitive::TailRotary
            | NumericalPrimitive::SinkAttention
            | NumericalPrimitive::ActivationQuantization
            | NumericalPrimitive::KvFakeQuantization
            | NumericalPrimitive::Bf16Rounding
            | NumericalPrimitive::PrefixAttention
            | NumericalPrimitive::CompressorPool
            | NumericalPrimitive::DeviceCopy
            | NumericalPrimitive::OverlappedCompressorPool
            | NumericalPrimitive::HadamardFp4
            | NumericalPrimitive::EngramGate
            | NumericalPrimitive::IndexerScore
            | NumericalPrimitive::RowGather
            | NumericalPrimitive::GatedProduct
            | NumericalPrimitive::SequentialLinear
            | NumericalPrimitive::LowRankHyperConnection
            | NumericalPrimitive::GatedDeltaNet
            | NumericalPrimitive::GroupedAttention
            | NumericalPrimitive::NgramEmbedding
            | NumericalPrimitive::BlockScaledE2m1Linear
            | NumericalPrimitive::PackedRoutedExperts
            | NumericalPrimitive::RoundedElementwise => {
                panic!(
                    "packed, block-scaled and hyper-connection spans have their own geometry probes"
                )
            }
            NumericalPrimitive::RmsNormalization => [1., 2., 3., 4.],
            NumericalPrimitive::Rotary => [1.; 4],
            NumericalPrimitive::SingleTokenAttention => [3., 4., 5., 6.],
            NumericalPrimitive::Residual => [3., 5., 7., 9.],
            NumericalPrimitive::Silu => [0.7310586; 4],
            NumericalPrimitive::Multiply => [2., 4., 6., 8.],
            NumericalPrimitive::Scale => [2.; 4],
        };
        assert_eq!(&actual[4..20], bytes(&expected));
        for (i, a) in buffers.iter().enumerate() {
            let actual = ok(b.read_allocation_bytes(a, 0, 24));
            assert_eq!(&actual[4..20], values[i]);
            assert_eq!(&actual[..4], [0xaa; 4]);
            assert_eq!(&actual[20..], [0xaa; 4]);
        }
    }
}
#[test]
fn every_misaligned_or_truncated_operand_is_rejected_before_writes() {
    for p in PRIMITIVES {
        for changed in 0..=count(p) {
            for misaligned in [false, true] {
                let mut b = ReferenceDeviceMemory::new();
                let inputs: Vec<_> = (0..3).map(|_| allocation(&mut b, &[0; 24])).collect();
                let mut output = allocation(&mut b, &[0xaa; 24]);
                let before = ok(b.probe().timeline()).len();
                let span = |index| {
                    if index == changed {
                        if misaligned { (1, 16) } else { (0, 12) }
                    } else {
                        (0, 16)
                    }
                };
                let views = std::array::from_fn(|i| {
                    let (o, n) = span(i);
                    ok(DeviceAllocationView::new(&inputs[i], o, n))
                });
                let (o, n) = span(count(p));
                assert!(
                    execute(
                        &mut b,
                        p,
                        views,
                        ok(DeviceAllocationViewMut::new(&mut output, o, n))
                    )
                    .is_err(),
                    "{p:?} operand {changed}"
                );
                assert_eq!(ok(b.probe().timeline()).len(), before);
                assert_eq!(ok(b.read_allocation_bytes(&output, 0, 24)), [0xaa; 24]);
            }
        }
    }
}
