#![allow(
    clippy::question_mark,
    reason = "Atlas requires explicit match-based Result propagation at subsystem boundaries"
)]

use std::time::Instant;

use atlas_backend::{
    BlockScaledFp8Geometry, BlockScaledFp8LinearBackend, DeviceAllocationView,
    DeviceAllocationViewMut, DeviceMemoryBackend, HyperConnectionExecutionBackend,
    HyperConnectionGeometry, PackedF4ExecutionBackend, PackedF4Geometry,
    SinkAttentionExecutionBackend, SinkAttentionGeometry, TailRotaryExecutionBackend,
    TailRotaryGeometry, UnweightedRmsGeometry, UnweightedRmsNormalizationExecutionBackend,
};
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::StoredDType;
use atlas_testkit::ok;

const REPEATS: u32 = 20;

fn filled(
    memory: &mut RocmDeviceMemory,
    bytes: u64,
    f32_ones: bool,
) -> <RocmDeviceMemory as DeviceMemoryBackend>::Allocation {
    let mut allocation = ok(memory.allocate_device_bytes(bytes));
    let host: Vec<u8> = if f32_ones {
        (0..bytes / 4).flat_map(|_| 0.5_f32.to_le_bytes()).collect()
    } else {
        // 0x38..0x47 stays clear of the E4M3 NaN and the E8M0 NaN/zero codes.
        (0..bytes).map(|i| 0x38 + (i % 15) as u8).collect()
    };
    ok(memory.populate_device_allocation_from_host(&mut allocation, 0, &host));
    allocation
}

fn mean_ms(mut run: impl FnMut()) -> f64 {
    run();
    let started = Instant::now();
    for _ in 0..REPEATS {
        run();
    }
    started.elapsed().as_secs_f64() * 1000.0 / f64::from(REPEATS)
}

#[test]
#[ignore = "requires a ROCm device (ATLAS_ROCM_TEST_ORDINAL); no checkpoint needed"]
fn kernel_micro_rocm() {
    let (device, _) = match crate::forward::real::selected_device() {
        Ok(value) => value,
        Err(error) => panic!("{error}"),
    };
    let mut memory = match RocmDeviceMemory::open(device) {
        Ok(value) => value,
        Err(error) => panic!("device unavailable: {error}"),
    };
    for (name, columns, rows) in [
        ("fp8 wq_a 4096->1024", 4096_u64, 1024_u64),
        ("fp8 wq_b 1024->32768", 1024, 32768),
        ("fp8 wkv 4096->512", 4096, 512),
        ("fp8 wo_a group 4096->1024 (x8 per layer)", 4096, 1024),
        ("fp8 wo_b 8192->4096", 8192, 4096),
    ] {
        let g = ok(BlockScaledFp8Geometry::new(columns, rows));
        let x = filled(&mut memory, g.input_bytes(), true);
        let w = filled(&mut memory, g.weight_bytes(), false);
        let s = filled(&mut memory, g.scale_bytes(), false);
        let mut y = ok(memory.allocate_device_bytes(g.output_bytes()));
        let ms = mean_ms(|| {
            ok(memory.execute_block_scaled_fp8_linear_to_f32(
                ok(DeviceAllocationView::new(&x, 0, g.input_bytes())),
                ok(DeviceAllocationView::new(&w, 0, g.weight_bytes())),
                ok(DeviceAllocationView::new(&s, 0, g.scale_bytes())),
                g,
                ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
            ));
            ok(memory.synchronize_block_scaled_fp8_linear());
        });
        println!("micro {name}: {ms:.3} ms");
    }
    for (name, columns, rows) in [
        ("f4 expert w1/w3 4096->2048", 4096_u64, 2048_u64),
        ("f4 expert w2 2048->4096", 2048, 4096),
    ] {
        let g = ok(PackedF4Geometry::new(columns, rows));
        let x = filled(&mut memory, columns * 4, true);
        let w = filled(&mut memory, g.weight_bytes(), false);
        let s = filled(&mut memory, g.scale_bytes(), false);
        let mut y = ok(memory.allocate_device_bytes(rows * 4));
        let ms = mean_ms(|| {
            ok(memory.execute_packed_f4_to_f32(
                ok(DeviceAllocationView::new(&x, 0, columns * 4)),
                ok(DeviceAllocationView::new(&w, 0, g.weight_bytes())),
                ok(DeviceAllocationView::new(&s, 0, g.scale_bytes())),
                g,
                ok(DeviceAllocationViewMut::new(&mut y, 0, rows * 4)),
            ));
            ok(memory.synchronize_packed_f4());
        });
        println!("micro {name}: {ms:.3} ms");
    }
    let g = ok(HyperConnectionGeometry::new(4, 4096, 20, 1e-6, 1e-6));
    let streams = filled(&mut memory, g.stream_bytes(), true);
    let hc_fn = filled(&mut memory, g.weight_bytes(), true);
    let base = filled(&mut memory, g.base_bytes(), true);
    let scale = filled(&mut memory, g.scale_bytes(), true);
    let mut coefficients = ok(memory.allocate_device_bytes(g.coefficient_bytes()));
    let mut mixed = ok(memory.allocate_device_bytes(g.hidden_bytes()));
    let mut post = ok(memory.allocate_device_bytes(g.stream_bytes()));
    let coefficient_ms = mean_ms(|| {
        ok(memory.execute_hyper_connection_coefficients(
            ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
            ok(DeviceAllocationView::new(&hc_fn, 0, g.weight_bytes())),
            ok(DeviceAllocationView::new(&base, 0, g.base_bytes())),
            ok(DeviceAllocationView::new(&scale, 0, g.scale_bytes())),
            g,
            ok(DeviceAllocationViewMut::new(
                &mut coefficients,
                0,
                g.coefficient_bytes(),
            )),
        ));
        ok(memory.synchronize_hyper_connection_coefficients());
    });
    println!("micro hc coefficients: {coefficient_ms:.3} ms");
    let mix_ms = mean_ms(|| {
        ok(memory.execute_hyper_connection_mix(
            ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
            ok(DeviceAllocationView::new(
                &coefficients,
                0,
                g.coefficient_bytes(),
            )),
            g,
            ok(DeviceAllocationViewMut::new(
                &mut mixed,
                0,
                g.hidden_bytes(),
            )),
        ));
        ok(memory.synchronize_hyper_connection_mix());
    });
    println!("micro hc mix: {mix_ms:.3} ms");
    let post_ms = mean_ms(|| {
        ok(memory.execute_hyper_connection_post(
            ok(DeviceAllocationView::new(&mixed, 0, g.hidden_bytes())),
            ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
            ok(DeviceAllocationView::new(
                &coefficients,
                0,
                g.coefficient_bytes(),
            )),
            g,
            ok(DeviceAllocationViewMut::new(&mut post, 0, g.stream_bytes())),
        ));
        ok(memory.synchronize_hyper_connection_post());
    });
    println!("micro hc post: {post_ms:.3} ms");
    let rms = ok(UnweightedRmsGeometry::new(64, 512, 1e-6));
    let x = filled(&mut memory, rms.bytes(), true);
    let mut y = ok(memory.allocate_device_bytes(rms.bytes()));
    let ms = mean_ms(|| {
        ok(memory.execute_unweighted_rms_normalization(
            ok(DeviceAllocationView::new(&x, 0, rms.bytes())),
            rms,
            ok(DeviceAllocationViewMut::new(&mut y, 0, rms.bytes())),
        ));
        ok(memory.synchronize_unweighted_rms_normalization());
    });
    println!("micro head rms 64x512: {ms:.3} ms");
    let rot = ok(TailRotaryGeometry::new(
        64, 512, 64, 10000.0, None, 0, false,
    ));
    let ms = mean_ms(|| {
        ok(memory.execute_tail_rotary(
            ok(DeviceAllocationView::new(&x, 0, rot.bytes())),
            rot,
            ok(DeviceAllocationViewMut::new(&mut y, 0, rot.bytes())),
        ));
        ok(memory.synchronize_tail_rotary());
    });
    println!("micro tail rotary 64x512: {ms:.3} ms");
    let sink = ok(SinkAttentionGeometry::new(64, 512, 1, StoredDType::F32));
    let keys = filled(&mut memory, sink.key_bytes(), true);
    let sinks = filled(&mut memory, sink.sink_bytes(), true);
    let mut out = ok(memory.allocate_device_bytes(sink.query_bytes()));
    let ms = mean_ms(|| {
        ok(memory.execute_sink_attention(
            ok(DeviceAllocationView::new(&x, 0, sink.query_bytes())),
            ok(DeviceAllocationView::new(&keys, 0, sink.key_bytes())),
            ok(DeviceAllocationView::new(&sinks, 0, sink.sink_bytes())),
            sink,
            ok(DeviceAllocationViewMut::new(
                &mut out,
                0,
                sink.query_bytes(),
            )),
        ));
        ok(memory.synchronize_sink_attention());
    });
    println!("micro sink attention 64x512x1: {ms:.3} ms");
}
