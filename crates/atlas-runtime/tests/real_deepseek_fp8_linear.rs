#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
#[path = "support/deepseek_v4_oracle/mod.rs"]
mod oracle;

use std::time::Instant;

use atlas_backends::{
    BlockScaledFp8Geometry, BlockScaledFp8LinearBackend, BoundedF32ReadbackBackend,
    DeviceAllocationView, DeviceAllocationViewMut, ReferenceDeviceMemory,
};
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::{BlockScaledFp8Pair, TensorId};
use atlas_models::{
    ModelAdapter,
    deepseek_v4::{DeepSeekV4FlashAdapter, DeepSeekV4FlashConfig},
};
use oracle::config::{NumericsMode, OracleSettings};
use oracle::model;
use oracle::ops::{self, Weight};
use oracle::safetensors::Checkpoint;

const WEIGHT_NAME: &str = "layers.0.attn.wq_a.weight";
const SCALE_NAME: &str = "layers.0.attn.wq_a.scale";

fn ok<T, E: std::fmt::Debug>(r: Result<T, E>) -> T {
    match r {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn evaluate<B: BlockScaledFp8LinearBackend + BoundedF32ReadbackBackend>(
    backend: &mut B,
    geometry: BlockScaledFp8Geometry,
    x: &[f32],
    codes: &[u8],
    scales: &[u8],
) -> Vec<f32> {
    let input_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut input = ok(backend.allocate_device_bytes(geometry.input_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut input, 0, &input_bytes));
    let mut weights = ok(backend.allocate_device_bytes(geometry.weight_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut weights, 0, codes));
    let mut scale = ok(backend.allocate_device_bytes(geometry.scale_bytes()));
    ok(backend.populate_device_allocation_from_host(&mut scale, 0, scales));
    let mut output = ok(backend.allocate_device_bytes(geometry.output_bytes()));
    ok(backend.synchronize_device_transfers());
    ok(backend.execute_block_scaled_fp8_linear_to_f32(
        ok(DeviceAllocationView::new(&input, 0, geometry.input_bytes())),
        ok(DeviceAllocationView::new(
            &weights,
            0,
            geometry.weight_bytes(),
        )),
        ok(DeviceAllocationView::new(&scale, 0, geometry.scale_bytes())),
        geometry,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            geometry.output_bytes(),
        )),
    ));
    ok(backend.synchronize_block_scaled_fp8_linear());
    let mut values = vec![0.0; geometry.out_features() as usize];
    ok(backend.read_f32_slice(
        ok(DeviceAllocationView::new(
            &output,
            0,
            geometry.output_bytes(),
        )),
        &mut values,
    ));
    ok(backend.synchronize_f32_readback());
    for allocation in [&mut input, &mut weights, &mut scale, &mut output] {
        ok(backend.release_device_allocation(allocation));
    }
    values
}

fn first_bit_mismatch(actual: &[f32], expected: &[f32]) -> Option<usize> {
    actual
        .iter()
        .zip(expected)
        .position(|(a, e)| a.to_bits() != e.to_bits())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
        .fold(0.0, f64::max)
}

fn l2(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|v| f64::from(*v) * f64::from(*v))
        .sum::<f64>()
        .sqrt()
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layer0_wq_a_matches_oracle_on_cpu_and_rocm() {
    let settings = match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(value) => value,
        Err(error) => panic!("oracle configuration error: {error}"),
    };

    let oracle_started = Instant::now();
    let oracle_checkpoint = ok(Checkpoint::open(&settings.root));
    let args = ok(model::load_model_args(&oracle_checkpoint));
    let x = ok(model::layer0_attn_norm_input(
        &oracle_checkpoint,
        &args,
        settings.token,
        NumericsMode::F32,
    ));
    let (out_features, in_features) = (args.q_lora_rank, args.dim);
    ok(oracle_checkpoint.expect(WEIGHT_NAME, &["F8_E4M3"], &[out_features, in_features]));
    let oracle_weight = Weight::Fp8 {
        out: out_features,
        inp: in_features,
        codes: ok(oracle_checkpoint.read_all(WEIGHT_NAME)),
        scales: ok(oracle_checkpoint.read_all(SCALE_NAME)),
    };
    let expected = ok(ops::linear(&x, &oracle_weight, NumericsMode::F32));
    let oracle_us = oracle_started.elapsed().as_micros();
    assert_eq!(x.len(), in_features);
    assert_eq!(expected.len(), out_features);

    let read_started = Instant::now();
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        settings.root.join("model.safetensors.index.json"),
    )));
    let config: DeepSeekV4FlashConfig = ok(serde_json::from_slice(&ok(std::fs::read(
        settings.root.join("config.json"),
    ))));
    let plan = ok(DeepSeekV4FlashAdapter.build_plan(&config, &index));
    let weight_spec = plan
        .tensor(TensorId::from_name(WEIGHT_NAME))
        .expect("plan binds wq_a weight");
    let scale_spec = plan
        .tensor(TensorId::from_name(SCALE_NAME))
        .expect("plan binds wq_a scale");
    let pair = ok(BlockScaledFp8Pair::new(weight_spec, scale_spec));
    assert_eq!(pair.out_features(), out_features as u64);
    assert_eq!(pair.in_features(), in_features as u64);
    let geometry = ok(BlockScaledFp8Geometry::new(
        pair.in_features(),
        pair.out_features(),
    ));
    assert_eq!(
        [geometry.scale_rows(), geometry.scale_columns()],
        pair.scale_shape()
    );
    let codes = ok(index.read_tensor_payload_exact(weight_spec.name(), geometry.weight_bytes()))
        .bytes()
        .to_vec();
    let scales = ok(index.read_tensor_payload_exact(scale_spec.name(), geometry.scale_bytes()))
        .bytes()
        .to_vec();
    let read_us = read_started.elapsed().as_micros();
    match &oracle_weight {
        Weight::Fp8 {
            codes: oracle_codes,
            scales: oracle_scales,
            ..
        } => {
            assert!(
                codes == *oracle_codes,
                "weight bytes differ between readers"
            );
            assert!(
                scales == *oracle_scales,
                "scale bytes differ between readers"
            );
        }
        Weight::Fp4 { .. } => panic!("wq_a must be FP8"),
    }

    let cpu_started = Instant::now();
    let cpu = evaluate(
        &mut ReferenceDeviceMemory::new(),
        geometry,
        &x,
        &codes,
        &scales,
    );
    let cpu_us = cpu_started.elapsed().as_micros();
    #[cfg(feature = "rocm")]
    let checkpoint_bytes = geometry.weight_bytes() + geometry.scale_bytes();
    println!(
        "real_fp8_linear tensor=layer0.wq_a out={out_features} in={in_features} token={} weight_bytes={} scale_bytes={} input_bytes={} output_bytes={} oracle_us={oracle_us} checkpoint_read_us={read_us} cpu_us={cpu_us}",
        settings.token,
        geometry.weight_bytes(),
        geometry.scale_bytes(),
        geometry.input_bytes(),
        geometry.output_bytes(),
    );
    println!(
        "cpu_vs_oracle max_abs_diff={:e} output_l2={:e} diff_bit_mismatches={}",
        max_abs_diff(&cpu, &expected),
        l2(&expected),
        cpu.iter()
            .zip(&expected)
            .filter(|(a, e)| a.to_bits() != e.to_bits())
            .count()
    );
    assert!(cpu.iter().all(|v| v.is_finite()));
    if let Some(i) = first_bit_mismatch(&cpu, &expected) {
        panic!(
            "CPU reference differs from the oracle at {i}: {} vs {}",
            cpu[i], expected[i]
        );
    }

    #[cfg(feature = "rocm")]
    {
        use atlas_backends::{
            BackendKind, DeviceDiscovery, DeviceId, DeviceSelection, RocmBackend, RocmDeviceMemory,
            select_device,
        };
        let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
            Ok(value) => ok(value.parse::<u32>()),
            Err(_) => 0,
        };
        let device = ok(select_device(
            &ok(RocmBackend::new().enumerate_devices()),
            DeviceSelection::Exact(DeviceId::new(BackendKind::Rocm, ordinal)),
        ));
        println!(
            "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
            device.id(),
            device.name(),
            device.architecture().unwrap_or("unknown")
        );
        let mut gpu = ok(RocmDeviceMemory::open(device));
        let gpu_started = Instant::now();
        let rocm = evaluate(&mut gpu, geometry, &x, &codes, &scales);
        let gpu_us = gpu_started.elapsed().as_micros();
        println!(
            "rocm_vs_cpu max_abs_diff={:e} output_l2={:e} h2d_bytes={} readback_bytes={} end_to_end_us={gpu_us} (includes allocation, transfer, execution, readback; not a kernel benchmark)",
            max_abs_diff(&rocm, &cpu),
            l2(&cpu),
            checkpoint_bytes + geometry.input_bytes(),
            geometry.output_bytes()
        );
        if let Some(i) = first_bit_mismatch(&rocm, &cpu) {
            panic!(
                "ROCm differs from the CPU reference at {i}: {} vs {}",
                rocm[i], cpu[i]
            );
        }
    }
    #[cfg(not(feature = "rocm"))]
    println!("rocm feature disabled: CPU-vs-oracle check only");
}
