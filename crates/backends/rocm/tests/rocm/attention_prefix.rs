use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_core::StoredDType;
use atlas_testkit::ok;
fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}
trait TestMemory:
    RmsNormalizationExecutionBackend
    + RotaryExecutionBackend
    + SingleTokenAttentionExecutionBackend
    + ResidualExecutionBackend
{
    fn read(&self, a: &Self::Allocation) -> Vec<u8>;
}
impl TestMemory for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
impl TestMemory for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
fn evaluate<B: TestMemory>(
    b: &mut B,
    p: NumericalPrimitive,
    dtype: StoredDType,
    position: u64,
) -> (Vec<u8>, u64) {
    let x: Vec<f32> = (0..16).map(|n| (n as f32 - 7.) / 8.).collect();
    let weights: Vec<f32> = (0..16).map(|n| (n as f32 + 1.) / 4.).collect();
    let w = if dtype == StoredDType::Bf16 {
        weights
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    } else {
        bytes(&weights)
    };
    let payloads = [bytes(&x), w, bytes(&weights)];
    let mut allocations = vec![];
    let mut count = 64;
    for data in payloads {
        count += data.len() as u64;
        let mut a = ok(b.allocate_device_bytes(data.len() as u64));
        ok(b.populate_device_allocation_from_host(&mut a, 0, &data));
        allocations.push(a);
    }
    ok(b.wait());
    let mut output = ok(b.allocate_device_bytes(64));
    let input = ok(DeviceAllocationView::new(&allocations[0], 0, 64));
    let other = ok(DeviceAllocationView::new(
        &allocations[1],
        0,
        allocations[1].byte_len(),
    ));
    let third = ok(DeviceAllocationView::new(&allocations[2], 0, 64));
    let out = ok(DeviceAllocationViewMut::new(&mut output, 0, 64));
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
        | NumericalPrimitive::BlockScaledE2m1Linear
        | NumericalPrimitive::PackedRoutedExperts
        | NumericalPrimitive::LowRankHyperConnection
        | NumericalPrimitive::GatedDeltaNet
        | NumericalPrimitive::GroupedAttention
        | NumericalPrimitive::NgramEmbedding
        | NumericalPrimitive::RoundedElementwise => {
            panic!(
                "packed, block-scaled and hyper-connection primitives have their own comparison target"
            )
        }
        NumericalPrimitive::Silu | NumericalPrimitive::Multiply | NumericalPrimitive::Scale => {
            panic!("expert primitives have their own comparison target")
        }
        NumericalPrimitive::RmsNormalization => {
            ok(b.execute_rms_normalization(input, other, 16, dtype, 1e-5, out));
            ok(b.wait());
        }
        NumericalPrimitive::Rotary => {
            ok(b.execute_rotary(
                input,
                ok(RotaryParameters::new(2, 8, 6, 10000., position)),
                out,
            ));
            ok(b.wait());
        }
        NumericalPrimitive::SingleTokenAttention => {
            ok(b.execute_single_token_attention(input, other, third, 2, 8, out));
            ok(b.wait());
        }
        NumericalPrimitive::Residual => {
            ok(b.execute_residual_add(input, other, 16, out));
            ok(b.wait());
        }
    }
    let result = b.read(&output);
    ok(b.release_device_allocation(&mut output));
    for mut a in allocations {
        ok(b.release_device_allocation(&mut a));
    }
    (result, count)
}
#[test]
#[ignore = "requires accessible ROCm hardware and /dev/kfd"]
fn rocm_attention_primitives_match_cpu() {
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let devices = ok(RocmBackend::new().enumerate_devices());
    let device = ok(select_device(
        &devices,
        DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={} device={} architecture={}",
        device.id(),
        ordinal,
        device.name(),
        device.architecture().unwrap_or("unknown")
    );
    let mut gpu = ok(RocmDeviceMemory::open(device));
    let mut cpu = ReferenceDeviceMemory::with_reported_capacity(256);
    let started = std::time::Instant::now();
    let mut count = 0;
    for (p, dtype, position) in [
        (NumericalPrimitive::RmsNormalization, StoredDType::F32, 0),
        (NumericalPrimitive::RmsNormalization, StoredDType::Bf16, 0),
        (NumericalPrimitive::Rotary, StoredDType::F32, 0),
        (NumericalPrimitive::Rotary, StoredDType::F32, 1),
        (NumericalPrimitive::Rotary, StoredDType::F32, 7),
        (
            NumericalPrimitive::SingleTokenAttention,
            StoredDType::F32,
            0,
        ),
        (NumericalPrimitive::Residual, StoredDType::F32, 0),
    ] {
        let (expected, _) = evaluate(&mut cpu, p, dtype, position);
        let (actual, n) = evaluate(&mut gpu, p, dtype, position);
        count += n;
        for (a, b) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
        {
            let a = f32::from_le_bytes(*a);
            let b = f32::from_le_bytes(*b);
            assert!(
                (a - b).abs() <= 2e-6 * (1. + b.abs()),
                "{p:?} {dtype:?} position={position}: {a} vs {b}"
            );
        }
    }
    println!(
        "attention primitives bytes_processed={count} elapsed_us={}",
        started.elapsed().as_micros()
    );
}
