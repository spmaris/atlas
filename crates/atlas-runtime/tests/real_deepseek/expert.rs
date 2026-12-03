//! Stored-weight/F32 activation oracle, NOT the upstream activation-quantized
//! full-model path. The selected expert and input are explicit, not router output.
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_backend_rocm::*;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::*;
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use atlas_testkit::ok;
struct Projection {
    geometry: PackedF4Geometry,
    weights: Vec<u8>,
    scales: Vec<u8>,
}
trait TestBackend:
    PackedF4ExecutionBackend
    + SiluExecutionBackend
    + MultiplyExecutionBackend
    + ScaleExecutionBackend
    + atlas_backend::GatedProductExecutionBackend
{
    fn read(&self, a: &Self::Allocation) -> Vec<u8>;
}
impl TestBackend for ReferenceDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
impl TestBackend for RocmDeviceMemory {
    fn read(&self, a: &Self::Allocation) -> Vec<u8> {
        ok(self.read_allocation_bytes(a, 0, a.byte_len()))
    }
}
fn load<B: DeviceMemoryBackend>(b: &mut B, payload: &[u8]) -> B::Allocation {
    let mut a = ok(b.allocate_device_bytes(payload.len() as u64));
    ok(b.populate_device_allocation_from_host(&mut a, 0, payload));
    a
}
fn evaluate<B: TestBackend>(
    b: &mut B,
    p: ExpertPlan,
    projections: &[Projection; 3],
) -> Vec<Vec<u8>> {
    let input: Vec<u8> = (0..p.hidden_size())
        .flat_map(|i| (((i % 17) as f32 - 8.) / 1024.).to_le_bytes())
        .collect();
    let mut x = load(b, &input);
    let mut weights = vec![];
    for projection in projections {
        weights.push((load(b, &projection.weights), load(b, &projection.scales)));
    }
    ok(b.synchronize_device_transfers());
    let n = p.intermediate_size() * 4;
    let h = p.hidden_size() * 4;
    let mut gate = ok(b.allocate_device_bytes(n));
    let mut up = ok(b.allocate_device_bytes(n));
    let mut silu = ok(b.allocate_device_bytes(n));
    let mut product = ok(b.allocate_device_bytes(n));
    let mut scaled = ok(b.allocate_device_bytes(n));
    let mut down = ok(b.allocate_device_bytes(h));
    for (i, out) in [(0, &mut gate), (1, &mut up)] {
        ok(b.execute_packed_f4_to_f32(
            ok(DeviceAllocationView::new(&x, 0, h)),
            ok(DeviceAllocationView::new(
                &weights[i].0,
                0,
                projections[i].geometry.weight_bytes(),
            )),
            ok(DeviceAllocationView::new(
                &weights[i].1,
                0,
                projections[i].geometry.scale_bytes(),
            )),
            projections[i].geometry,
            ok(DeviceAllocationViewMut::new(out, 0, n)),
        ));
        ok(b.synchronize_packed_f4());
    }
    ok(b.execute_silu(
        ok(DeviceAllocationView::new(&gate, 0, n)),
        p.intermediate_size(),
        p.clamp_limit(),
        ok(DeviceAllocationViewMut::new(&mut silu, 0, n)),
    ));
    ok(b.synchronize_silu());
    ok(b.execute_multiply(
        ok(DeviceAllocationView::new(&silu, 0, n)),
        ok(DeviceAllocationView::new(&up, 0, n)),
        p.intermediate_size(),
        p.clamp_limit(),
        ok(DeviceAllocationViewMut::new(&mut product, 0, n)),
    ));
    ok(b.synchronize_multiply());
    // One explicit externally supplied routing weight, applied before down as
    // declared by the adapter, not fabricated from an arbitrary router score.
    ok(b.execute_scale(
        ok(DeviceAllocationView::new(&product, 0, n)),
        p.intermediate_size(),
        0.5,
        ok(DeviceAllocationViewMut::new(&mut scaled, 0, n)),
    ));
    ok(b.synchronize_scale());
    ok(b.execute_packed_f4_to_f32(
        ok(DeviceAllocationView::new(&scaled, 0, n)),
        ok(DeviceAllocationView::new(
            &weights[2].0,
            0,
            projections[2].geometry.weight_bytes(),
        )),
        ok(DeviceAllocationView::new(
            &weights[2].1,
            0,
            projections[2].geometry.scale_bytes(),
        )),
        projections[2].geometry,
        ok(DeviceAllocationViewMut::new(&mut down, 0, h)),
    ));
    ok(b.synchronize_packed_f4());
    let mut outputs = vec![];
    for a in [
        &mut gate,
        &mut up,
        &mut silu,
        &mut product,
        &mut scaled,
        &mut down,
    ] {
        outputs.push(b.read(a));
        ok(b.release_device_allocation(a));
    }
    for (mut w, mut s) in weights {
        ok(b.release_device_allocation(&mut w));
        ok(b.release_device_allocation(&mut s));
    }
    ok(b.release_device_allocation(&mut x));
    outputs
}
#[test]
#[ignore = "requires the local DeepSeek checkpoint and ROCm ordinal 0"]
fn one_real_packed_expert_matches_f32_storage_oracle() {
    let root =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/DeepSeek-V4-Flash");
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        root.join("model.safetensors.index.json"),
    )));
    let config: DeepSeekV4FlashConfig = ok(serde_json::from_slice(&ok(std::fs::read(
        root.join("config.json"),
    ))));
    let plan = ok(DeepSeekV4FlashAdapter.build_plan(&config, &index));
    let op = plan
        .operations()
        .iter()
        .find(|o| o.kind() == &OperationKind::SparseExperts { layer: 0 })
        .expect("sparse operation");
    let p = op.expert_execution().expect("expert semantics");
    assert_eq!(p.clamp_limit(), 10.);
    assert_eq!(p.weight_placement(), RoutingWeightPlacement::BeforeDown);
    let group = plan
        .weight_groups()
        .find(|g| {
            g.kind()
                == &WeightGroupKind::Expert {
                    layer: 0,
                    expert: 0,
                }
        })
        .expect("selected expert");
    let decision = RoutingDecision::new(vec![ExpertSelection::new(group.id(), 0, 1., Some(0.5))]);
    assert_eq!(decision.selections().len(), 1);
    let started = std::time::Instant::now();
    let mut projections = vec![];
    let mut checkpoint_bytes = 0;
    for role in [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertDownWeight,
    ] {
        let id = group
            .members()
            .find(|m| m.role() == role)
            .expect("projection")
            .tensor();
        let spec = plan.tensor(id).expect("spec");
        let shape = spec.logical_shape();
        let geometry = ok(PackedF4Geometry::new(shape[1], shape[0]));
        let scale = plan
            .tensor(
                spec.quantization()
                    .and_then(|q| q.scale())
                    .expect("scale link"),
            )
            .expect("scale");
        let weights = ok(index.read_tensor_payload_exact(spec.name(), geometry.weight_bytes()))
            .bytes()
            .to_vec();
        let scales = ok(index.read_tensor_payload_exact(scale.name(), geometry.scale_bytes()))
            .bytes()
            .to_vec();
        checkpoint_bytes += geometry.weight_bytes() + geometry.scale_bytes();
        projections.push(Projection {
            geometry,
            weights,
            scales,
        });
    }
    let projections: [Projection; 3] = projections.try_into().ok().expect("three projections");
    let read_us = started.elapsed().as_micros();
    let expected = evaluate(&mut ReferenceDeviceMemory::new(), p, &projections);
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL")
        .map(|s| ok(s.parse()))
        .unwrap_or(0);
    let device = ok(select_device(
        &ok(RocmBackend::new().enumerate_devices()),
        DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
    ));
    println!(
        "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={} selected_group={} layer=0 selection_rank=0 initial_source=StorageLoad movement=StorageToHostToDevice",
        device.id(),
        device.name(),
        device.architecture().unwrap_or("unknown"),
        group.id().value()
    );
    let gpu_start = std::time::Instant::now();
    let actual = evaluate(&mut ok(RocmDeviceMemory::open(device)), p, &projections);
    for (stage, (a, e)) in actual.iter().zip(&expected).enumerate() {
        for (a, e) in a.as_chunks::<4>().0.iter().zip(e.as_chunks::<4>().0.iter()) {
            let a = f32::from_le_bytes(*a);
            let e = f32::from_le_bytes(*e);
            assert!(
                a.is_finite() && e.is_finite() && (a - e).abs() <= 2e-5 * (1. + e.abs()),
                "stage {stage}: {a} vs {e}"
            );
        }
    }
    let activation_bytes =
        p.hidden_size() * 4 + p.intermediate_size() * 4 * 5 + p.hidden_size() * 4;
    let readback_bytes = activation_bytes - p.hidden_size() * 4;
    println!(
        "real_expert checkpoint_bytes={checkpoint_bytes} checkpoint_read_us={read_us} h2d_bytes={} host_weight_bytes_retained={checkpoint_bytes} activation_bytes={activation_bytes} readback_bytes={readback_bytes} bytes_processed={} gpu_pipeline_elapsed_us={} total_elapsed_us={} f32_storage_reference=true full_quantized_model=false",
        checkpoint_bytes + p.hidden_size() * 4,
        checkpoint_bytes + activation_bytes + readback_bytes,
        gpu_start.elapsed().as_micros(),
        started.elapsed().as_micros()
    );
}
