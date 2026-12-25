use super::*;

pub trait QuantizationBackend:
    ActivationQuantizationExecutionBackend
    + KvFakeQuantizationExecutionBackend
    + Bf16RoundingExecutionBackend
    + BlockScaledFp8LinearBackend
    + PackedF4ExecutionBackend
    + UnweightedRmsNormalizationExecutionBackend
    + SinkAttentionExecutionBackend
    + BoundedF32ReadbackBackend
{
}

impl<
    B: ActivationQuantizationExecutionBackend
        + KvFakeQuantizationExecutionBackend
        + Bf16RoundingExecutionBackend
        + BlockScaledFp8LinearBackend
        + PackedF4ExecutionBackend
        + UnweightedRmsNormalizationExecutionBackend
        + SinkAttentionExecutionBackend
        + BoundedF32ReadbackBackend,
> QuantizationBackend for B
{
}

pub fn upload<B: DeviceMemoryBackend>(backend: &mut B, raw: &[u8]) -> B::Allocation {
    let mut a = ok(backend.allocate_device_bytes(raw.len() as u64));
    ok(backend.populate_device_allocation_from_host(&mut a, 0, raw));
    ok(backend.wait());
    a
}

pub fn view<A: DeviceAllocation>(allocation: &A) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(
        allocation,
        0,
        allocation.byte_len(),
    ))
}

pub fn view_of<A: DeviceAllocation>(
    allocation: &A,
    offset: u64,
    length: u64,
) -> DeviceAllocationView<'_, A> {
    ok(DeviceAllocationView::new(allocation, offset, length))
}

pub fn read<B: QuantizationBackend>(backend: &mut B, allocation: &B::Allocation) -> Vec<f32> {
    let mut values = vec![0.0_f32; (allocation.byte_len() / 4) as usize];
    ok(backend.read_f32_slice(view(allocation), &mut values));
    ok(backend.wait());
    values
}

pub fn release<B: DeviceMemoryBackend>(backend: &mut B, allocations: Vec<B::Allocation>) {
    for mut a in allocations {
        ok(backend.release_device_allocation(&mut a));
    }
}

pub fn run_act_quant<B: QuantizationBackend>(b: &mut B, x: &[f32], block: u64) -> Vec<f32> {
    let g = ok(ActivationQuantizationGeometry::new(x.len() as u64, block));
    let input = upload(b, &bytes(x));
    let mut output = upload(b, &vec![0xaa; g.output_bytes() as usize]);
    ok(b.execute_activation_quantization(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            g.output_bytes(),
        )),
    ));
    ok(b.wait());
    let values = read(b, &output);
    release(b, vec![input, output]);
    values
}

pub fn run_fake_quant<B: QuantizationBackend>(b: &mut B, x: &[f32], block: u64) -> Vec<f32> {
    let g = ok(KvFakeQuantizationGeometry::new(x.len() as u64, block));
    let mut span = upload(b, &bytes(x));
    ok(b.execute_kv_fake_quantization(
        ok(DeviceAllocationViewMut::new(&mut span, 0, g.bytes())),
        g,
    ));
    ok(b.wait());
    let values = read(b, &span);
    release(b, vec![span]);
    values
}

pub fn run_fp4_fake_quant<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    block: u64,
    scale: Fp4Scale,
) -> Vec<f32> {
    let g = ok(KvFakeQuantizationGeometry::with_format(
        x.len() as u64,
        block,
        FakeQuantizationFormat::Fp4(scale),
    ));
    let mut span = upload(b, &bytes(x));
    ok(b.execute_kv_fake_quantization(
        ok(DeviceAllocationViewMut::new(&mut span, 0, g.bytes())),
        g,
    ));
    ok(b.wait());
    let values = read(b, &span);
    release(b, vec![span]);
    values
}

pub fn run_round<B: QuantizationBackend>(b: &mut B, x: &[f32]) -> Vec<f32> {
    let g = ok(Bf16RoundingGeometry::new(x.len() as u64));
    let mut span = upload(b, &bytes(x));
    ok(b.execute_bf16_rounding(ok(DeviceAllocationViewMut::new(&mut span, 0, g.bytes())), g));
    ok(b.wait());
    let values = read(b, &span);
    release(b, vec![span]);
    values
}

pub fn run_fp8<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    act_scales: Option<&[f32]>,
    codes: &[u8],
    weight_scales: &[u8],
    cols: u64,
    rows: u64,
) -> Vec<f32> {
    let g = ok(BlockScaledFp8Geometry::new(cols, rows));
    run_fp8_blocks(b, x, act_scales, codes, weight_scales, g)
}

/// [`run_fp8`] for any scale block edge.
pub fn run_fp8_blocks<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    act_scales: Option<&[f32]>,
    codes: &[u8],
    weight_scales: &[u8],
    g: BlockScaledFp8Geometry,
) -> Vec<f32> {
    let input = upload(b, &bytes(x));
    let weights = upload(b, codes);
    let scales = upload(b, weight_scales);
    let mut output = upload(b, &vec![0xaa; g.output_bytes() as usize]);
    let activation = act_scales.map(|s| upload(b, &bytes(s)));
    let out = ok(DeviceAllocationViewMut::new(
        &mut output,
        0,
        g.output_bytes(),
    ));
    match &activation {
        Some(a) => ok(
            b.execute_block_scaled_fp8_linear_with_activation_scales_to_f32(
                view(&input),
                view(a),
                view(&weights),
                view(&scales),
                g,
                out,
            ),
        ),
        None => ok(b.execute_block_scaled_fp8_linear_to_f32(
            view(&input),
            view(&weights),
            view(&scales),
            g,
            out,
        )),
    }
    ok(b.wait());
    let values = read(b, &output);
    let mut all = vec![input, weights, scales, output];
    all.extend(activation);
    release(b, all);
    values
}

pub fn run_f4<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    act: Option<(&[f32], u64)>,
    packed: &[u8],
    weight_scales: &[u8],
    cols: u64,
    rows: u64,
) -> Vec<f32> {
    let g = ok(PackedF4Geometry::new(cols, rows));
    let input = upload(b, &bytes(x));
    let weights = upload(b, packed);
    let scales = upload(b, weight_scales);
    let mut output = upload(b, &vec![0xaa; (rows * 4) as usize]);
    let activation = act.map(|(s, _)| upload(b, &bytes(s)));
    let out = ok(DeviceAllocationViewMut::new(&mut output, 0, rows * 4));
    match (&activation, act) {
        (Some(a), Some((_, block))) => ok(b.execute_packed_f4_with_activation_scales_to_f32(
            view(&input),
            view(a),
            block,
            view(&weights),
            view(&scales),
            g,
            out,
        )),
        _ => ok(b.execute_packed_f4_to_f32(view(&input), view(&weights), view(&scales), g, out)),
    }
    ok(b.wait());
    let values = read(b, &output);
    let mut all = vec![input, weights, scales, output];
    all.extend(activation);
    release(b, all);
    values
}

pub fn run_rms<B: QuantizationBackend>(
    b: &mut B,
    x: &[f32],
    rows: u64,
    features: u64,
    epsilon: f32,
    bf16: bool,
) -> Vec<f32> {
    let mut g = ok(UnweightedRmsGeometry::new(rows, features, epsilon));
    if bf16 {
        g = g.with_bf16_rounding();
    }
    let input = upload(b, &bytes(x));
    let mut output = upload(b, &vec![0xaa; x.len() * 4]);
    ok(b.execute_unweighted_rms_normalization(
        view(&input),
        g,
        ok(DeviceAllocationViewMut::new(&mut output, 0, g.bytes())),
    ));
    ok(b.wait());
    let values = read(b, &output);
    release(b, vec![input, output]);
    values
}

pub fn run_sink<B: QuantizationBackend>(
    b: &mut B,
    q: &[f32],
    keys: &[f32],
    sinks: &[f32],
    heads: u64,
    head_dim: u64,
    bf16: bool,
) -> Vec<f32> {
    let key_count = keys.len() as u64 / head_dim;
    let mut g = ok(SinkAttentionGeometry::new(
        heads,
        head_dim,
        key_count,
        StoredDType::F32,
    ));
    if bf16 {
        g = g.with_bf16_rounding();
    }
    let query = upload(b, &bytes(q));
    let key = upload(b, &bytes(keys));
    let sink = upload(b, &bytes(sinks));
    let mut output = upload(b, &vec![0xaa; q.len() * 4]);
    ok(b.execute_sink_attention(
        view(&query),
        view(&key),
        view(&sink),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut output,
            0,
            g.query_bytes(),
        )),
    ));
    ok(b.wait());
    let values = read(b, &output);
    release(b, vec![query, key, sink, output]);
    values
}
