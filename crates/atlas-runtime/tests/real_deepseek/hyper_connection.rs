//! The CPU reference and ROCm must both be bit-identical to the oracle (every
//! kernel rounds each operation separately, so even the `expf` of the sigmoid
//! and softmax agrees on this data). Requires `ATLAS_DEEPSEEK_V4_ROOT`; never prints
//! paths.
#[allow(
    dead_code,
    reason = "this target uses a small part of the shared oracle"
)]
use atlas_oracle as oracle;

use std::time::Instant;

use atlas_backend::{
    BoundedF32ReadbackBackend, DeviceAllocationView, DeviceAllocationViewMut, DeviceMemoryBackend,
    HyperConnectionExecutionBackend, HyperConnectionGeometry, RmsNormalizationExecutionBackend,
    StreamCollapseGeometry,
};
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_checkpoint::{CheckpointIndex, CheckpointSource};
use atlas_core::StoredDType;
use oracle::config::{NumericsMode, OracleSettings};
use oracle::model;
use oracle::safetensors::Checkpoint;

use atlas_testkit::ok;

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct Weights {
    hc_fn: Vec<u8>,
    base: Vec<u8>,
    scale: Vec<u8>,
    attn_norm_bf16: Vec<u8>,
    head_fn: Vec<u8>,
    head_base: Vec<u8>,
    head_scale: Vec<u8>,
}

struct Atlas {
    hc_pre: Vec<f32>,
    attn_norm: Vec<f32>,
    coefficients: Vec<f32>,
    hc_post: Vec<f32>,
    head: Vec<f32>,
}

fn upload<B: DeviceMemoryBackend>(backend: &mut B, bytes: &[u8]) -> B::Allocation {
    let mut allocation = ok(backend.allocate_device_bytes(bytes.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut allocation, 0, bytes));
    allocation
}

fn read_back<B: BoundedF32ReadbackBackend>(
    backend: &mut B,
    allocation: &B::Allocation,
    count: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; count];
    ok(backend.read_f32_slice(
        ok(DeviceAllocationView::new(allocation, 0, count as u64 * 4)),
        &mut out,
    ));
    ok(backend.wait());
    out
}

fn view<A: atlas_backend::DeviceAllocation>(a: &A, bytes: u64) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(a, 0, bytes))
}

#[allow(clippy::too_many_arguments, reason = "explicit real-data operands")]
fn run_atlas<B>(
    backend: &mut B,
    streams: &[f32],
    weights: &Weights,
    attn_out: &[f32],
    dim: u64,
    hc_mult: u64,
    iterations: u32,
    norm_eps: f32,
    hc_eps: f32,
    qat: bool,
) -> Atlas
where
    B: HyperConnectionExecutionBackend
        + RmsNormalizationExecutionBackend
        + atlas_backend::Bf16RoundingExecutionBackend
        + atlas_backend::CompressorPoolExecutionBackend
        + atlas_backend::DeviceCopyExecutionBackend
        + BoundedF32ReadbackBackend
        + atlas_backend::OverlappedCompressorPoolExecutionBackend
        + atlas_backend::HadamardFp4ExecutionBackend
        + atlas_backend::IndexerScoreExecutionBackend
        + atlas_backend::RowAccumulationExecutionBackend
        + atlas_backend::RowGatherExecutionBackend
        + atlas_backend::GatedDeltaNetExecutionBackend
        + atlas_backend::GroupedAttentionExecutionBackend
        + atlas_backend::LowRankHyperConnectionExecutionBackend
        + atlas_backend::NgramEmbeddingExecutionBackend
        + atlas_backend::RoundedElementwiseExecutionBackend
        + atlas_backend::SequentialLinearExecutionBackend
        + atlas_backend::SequentialLinearGroupBackend
        + atlas_backend::GluLinearGatedAddBackend
        + atlas_backend::BlockScaledE2m1LinearBackend
        + atlas_backend::PackedRoutedExpertsBackend
        + atlas_backend::HostRowsBackend
        + atlas_backend::Qwen4RowsBackend
        + atlas_backend::AsyncF32ReadbackBackend
        + atlas_backend::ScaleExecutionBackend
        + atlas_backend::GatedProductExecutionBackend,
{
    // Under the QAT policy the reference returns BF16 from `hc_pre`, the site norm, `hc_post`
    // and `hc_head`; the coefficients stay F32.
    let round = |backend: &mut B, a: &mut B::Allocation, elements: u64| {
        if qat {
            let g = ok(atlas_backend::Bf16RoundingGeometry::new(elements));
            ok(backend.execute_bf16_rounding(ok(DeviceAllocationViewMut::new(a, 0, g.bytes())), g));
            ok(backend.wait());
        }
    };
    let g = ok(HyperConnectionGeometry::new(
        hc_mult, dim, iterations, norm_eps, hc_eps,
    ));
    let collapse = ok(StreamCollapseGeometry::new(hc_mult, dim, norm_eps, hc_eps));
    let x = upload(backend, &bytes_of(streams));
    let w = upload(backend, &weights.hc_fn);
    let base = upload(backend, &weights.base);
    let scale = upload(backend, &weights.scale);
    let norm = upload(backend, &weights.attn_norm_bf16);
    let attn = upload(backend, &bytes_of(attn_out));
    let head_fn = upload(backend, &weights.head_fn);
    let head_base = upload(backend, &weights.head_base);
    let head_scale = upload(backend, &weights.head_scale);
    let mut y = ok(backend.allocate_device_bytes(g.hidden_bytes()));
    let mut normed = ok(backend.allocate_device_bytes(g.hidden_bytes()));
    let mut coefficients = ok(backend.allocate_device_bytes(g.coefficient_bytes()));
    let mut post = ok(backend.allocate_device_bytes(g.stream_bytes()));
    let mut head = ok(backend.allocate_device_bytes(collapse.output_bytes()));
    ok(backend.wait());

    ok(backend.execute_hyper_connection_coefficients(
        view(&x, g.stream_bytes()),
        view(&w, g.weight_bytes()),
        view(&base, g.base_bytes()),
        view(&scale, g.scale_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut coefficients,
            0,
            g.coefficient_bytes(),
        )),
    ));
    ok(backend.wait());
    ok(backend.execute_hyper_connection_mix(
        view(&x, g.stream_bytes()),
        view(&coefficients, g.coefficient_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.hidden_bytes())),
    ));
    ok(backend.wait());
    round(backend, &mut y, dim);
    ok(backend.execute_rms_normalization(
        view(&y, g.hidden_bytes()),
        view(&norm, dim * 2),
        dim,
        StoredDType::Bf16,
        norm_eps,
        ok(DeviceAllocationViewMut::new(
            &mut normed,
            0,
            g.hidden_bytes(),
        )),
    ));
    ok(backend.wait());
    round(backend, &mut normed, dim);
    ok(backend.execute_hyper_connection_post(
        view(&attn, g.hidden_bytes()),
        view(&x, g.stream_bytes()),
        view(&coefficients, g.coefficient_bytes()),
        g,
        ok(DeviceAllocationViewMut::new(&mut post, 0, g.stream_bytes())),
    ));
    ok(backend.wait());
    round(backend, &mut post, hc_mult * dim);
    ok(backend.execute_hyper_connection_head(
        view(&x, collapse.stream_bytes()),
        view(&head_fn, collapse.weight_bytes()),
        view(&head_base, collapse.base_bytes()),
        view(&head_scale, collapse.scale_bytes()),
        collapse,
        ok(DeviceAllocationViewMut::new(
            &mut head,
            0,
            collapse.output_bytes(),
        )),
    ));
    ok(backend.wait());
    round(backend, &mut head, dim);
    let result = Atlas {
        hc_pre: read_back(backend, &y, dim as usize),
        attn_norm: read_back(backend, &normed, dim as usize),
        coefficients: read_back(backend, &coefficients, g.coefficient_features() as usize),
        hc_post: read_back(backend, &post, (hc_mult * dim) as usize),
        head: read_back(backend, &head, dim as usize),
    };
    for mut allocation in [
        x,
        w,
        base,
        scale,
        norm,
        attn,
        head_fn,
        head_base,
        head_scale,
        y,
        normed,
        coefficients,
        post,
        head,
    ] {
        ok(backend.release_device_allocation(&mut allocation));
    }
    result
}

fn ulp_distance(a: f32, b: f32) -> u64 {
    fn key(v: f32) -> i64 {
        let bits = v.to_bits() as i32;
        if bits < 0 {
            i64::from(i32::MIN) - i64::from(bits)
        } else {
            i64::from(bits)
        }
    }
    (key(a) - key(b)).unsigned_abs()
}

#[derive(Default)]
struct Diff {
    max_abs: f64,
    max_rel: f64,
    max_ulp: u64,
    mismatches: usize,
    total: usize,
}

fn compare(name: &str, actual: &[f32], reference: &[f32], bit_exact: bool) -> Diff {
    assert_eq!(actual.len(), reference.len(), "{name} length");
    let mut diff = Diff::default();
    for (index, (a, e)) in actual.iter().zip(reference).enumerate() {
        assert!(a.is_finite() && e.is_finite(), "{name}[{index}] not finite");
        let abs = (f64::from(*a) - f64::from(*e)).abs();
        diff.max_abs = diff.max_abs.max(abs);
        diff.max_rel = diff
            .max_rel
            .max(abs / f64::from(e.abs()).max(f64::from(f32::MIN_POSITIVE)));
        diff.max_ulp = diff.max_ulp.max(ulp_distance(*a, *e));
        diff.total += 1;
        if a.to_bits() != e.to_bits() {
            diff.mismatches += 1;
        }
        if bit_exact {
            assert_eq!(a.to_bits(), e.to_bits(), "{name}[{index}]: {a} vs {e}");
        } else {
            assert!(
                abs <= 1e-5 * (1.0 + f64::from(e.abs())),
                "{name}[{index}]: {a} vs {e}"
            );
        }
    }
    diff
}

fn report(label: &str, name: &str, diff: &Diff) {
    println!(
        "{label} {name}: values={} bit_mismatches={} max_abs={:e} max_rel={:e} max_ulp={}",
        diff.total, diff.mismatches, diff.max_abs, diff.max_rel, diff.max_ulp
    );
}

fn check(
    label: &str,
    atlas: &Atlas,
    oracle: &model::Layer0AttentionSite,
    head: &[f32],
    exact: bool,
) {
    let mut expected_coefficients = oracle.pre.clone();
    expected_coefficients.extend_from_slice(&oracle.post);
    expected_coefficients.extend_from_slice(&oracle.comb);
    for (name, actual, reference) in [
        ("hc_pre", &atlas.hc_pre, &oracle.hc_pre),
        ("attn_norm", &atlas.attn_norm, &oracle.attn_norm),
        ("coefficients", &atlas.coefficients, &expected_coefficients),
        ("hc_post", &atlas.hc_post, &oracle.hc_post),
        ("hc_head", &atlas.head, &head.to_vec()),
    ] {
        report(
            label,
            name,
            &compare(&format!("{label} {name}"), actual, reference, exact),
        );
    }
}

fn check_hyper_connection(qat: bool) {
    let settings = match OracleSettings::from_lookup(&|key| std::env::var(key).ok()) {
        Ok(value) => value,
        Err(error) => panic!("oracle configuration error: {error}"),
    };
    let oracle_started = Instant::now();
    let oracle_checkpoint = ok(Checkpoint::open(&settings.root));
    let args = ok(model::load_model_args(&oracle_checkpoint));
    let mode = if qat {
        NumericsMode::UpstreamQat
    } else {
        NumericsMode::F32
    };
    let site = ok(model::layer0_attention_site(
        &oracle_checkpoint,
        &args,
        settings.token,
        mode,
    ));
    let (head_streams, head_expected) = ok(model::head_collapse_of_embedding(
        &oracle_checkpoint,
        &args,
        settings.token,
        mode,
    ));
    let oracle_us = oracle_started.elapsed().as_micros();
    assert_eq!(
        head_streams, site.streams,
        "same replicated embedding input"
    );
    let (dim, hc_mult) = (args.dim as u64, args.hc_mult as u64);
    assert_eq!(site.streams.len() as u64, hc_mult * dim);

    let read_started = Instant::now();
    let index = ok(CheckpointIndex::open(CheckpointSource::Manifest(
        settings.root.join("model.safetensors.index.json"),
    )));
    let mix = (hc_mult + 2) * hc_mult;
    let flat = hc_mult * dim;
    let mut read_bytes = 0_u64;
    let mut read = |name: &str, bytes: u64| -> Vec<u8> {
        read_bytes += bytes;
        ok(index.read_tensor_payload_exact(name, bytes))
            .bytes()
            .to_vec()
    };
    let weights = Weights {
        hc_fn: read("layers.0.hc_attn_fn", mix * flat * 4),
        base: read("layers.0.hc_attn_base", mix * 4),
        scale: read("layers.0.hc_attn_scale", 12),
        attn_norm_bf16: read("layers.0.attn_norm.weight", dim * 2),
        head_fn: read("hc_head_fn", hc_mult * flat * 4),
        head_base: read("hc_head_base", hc_mult * 4),
        head_scale: read("hc_head_scale", 4),
    };
    let read_us = read_started.elapsed().as_micros();
    let cpu_started = Instant::now();
    let cpu = run_atlas(
        &mut ReferenceDeviceMemory::new(),
        &site.streams,
        &weights,
        &site.attn_out,
        dim,
        hc_mult,
        args.hc_sinkhorn_iters as u32,
        args.norm_eps,
        args.hc_eps,
        qat,
    );
    let cpu_us = cpu_started.elapsed().as_micros();
    println!(
        "real_hyper_connection token={} streams={hc_mult} hidden={dim} iterations={} weight_bytes_read={read_bytes} stream_bytes={} hc_fn_bytes={} oracle_us={oracle_us} checkpoint_read_us={read_us} cpu_us={cpu_us}",
        settings.token,
        args.hc_sinkhorn_iters,
        flat * 4,
        mix * flat * 4,
    );
    assert_eq!(floats(&weights.hc_fn).len() as u64, mix * flat);
    check("cpu_vs_oracle", &cpu, &site, &head_expected, true);

    #[cfg(feature = "rocm")]
    {
        use atlas_backend::{DeviceDiscovery, DeviceId, DeviceSelection, select_device};
        use atlas_backend_rocm::{RocmBackend, RocmDeviceMemory};
        let ordinal = match std::env::var("ATLAS_ROCM_TEST_ORDINAL") {
            Ok(value) => ok(value.parse::<u32>()),
            Err(_) => 0,
        };
        let device = ok(select_device(
            &ok(RocmBackend::new().enumerate_devices()),
            DeviceSelection::Exact(DeviceId::new(atlas_backend_rocm::ROCM_BACKEND, ordinal)),
        ));
        println!(
            "Atlas DeviceId={:?} ROCm ordinal={ordinal} device={} architecture={}",
            device.id(),
            device.name(),
            device.architecture().unwrap_or("unknown")
        );
        let mut gpu = ok(RocmDeviceMemory::open(device));
        let gpu_started = Instant::now();
        let rocm = run_atlas(
            &mut gpu,
            &site.streams,
            &weights,
            &site.attn_out,
            dim,
            hc_mult,
            args.hc_sinkhorn_iters as u32,
            args.norm_eps,
            args.hc_eps,
            qat,
        );
        let gpu_us = gpu_started.elapsed().as_micros();
        println!(
            "rocm end_to_end_us={gpu_us} h2d_bytes={} readback_bytes={} (includes allocation, transfer, execution, readback; not a kernel benchmark)",
            read_bytes + flat * 4 * 2 + dim * 4,
            (dim * 3 + hc_mult * dim + mix) * 4,
        );
        check("rocm_vs_oracle", &rocm, &site, &head_expected, true);
        report(
            "rocm_vs_cpu",
            "coefficients",
            &compare(
                "rocm_vs_cpu coefficients",
                &rocm.coefficients,
                &cpu.coefficients,
                true,
            ),
        );
    }
    #[cfg(not(feature = "rocm"))]
    println!("rocm feature disabled: CPU-vs-oracle check only");
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layer0_hyper_connection_matches_oracle_on_cpu_and_rocm() {
    check_hyper_connection(false);
}

#[test]
#[ignore = "requires ATLAS_DEEPSEEK_V4_ROOT (local DeepSeek-V4-Flash checkpoint); ROCm part also needs the rocm feature and a device"]
fn real_layer0_hyper_connection_matches_the_upstream_qat_oracle_on_cpu_and_rocm() {
    check_hyper_connection(true);
}
