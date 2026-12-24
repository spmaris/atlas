//! The merged sparse-MoE step of a few rows, whose routed experts and shared expert overlap on the device, against
//! the same step as separate calls that each wait for everything before them. Several steps run back to back through
//! the same scratch buffers, so a launch that starts before its inputs are written, or outlives its step, changes bits.
use super::qwen4_attention_heads::launches;
use super::qwen4_int8::{PRECISIONS, SUMMATIONS, int8};
use super::qwen4_support::*;
use atlas_backend::*;
use atlas_backend_rocm::RocmDeviceMemory;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

pub(crate) type Allocation = <RocmDeviceMemory as DeviceMemoryBackend>::Allocation;

const CANDIDATES: usize = 12;
const TOP_K: usize = 8;
const INTER: u64 = 512;
const SHARED: u64 = 512;
const STEPS: usize = 6;

/// An allocation and the bytes of it that are used.
pub(crate) type Stored = (Allocation, u64);

pub(crate) fn store(gpu: &mut RocmDeviceMemory, bytes: &[u8]) -> Stored {
    (upload(gpu, bytes), bytes.len() as u64)
}

pub(crate) fn whole(stored: &Stored) -> DeviceAllocationView<'_, Allocation> {
    view(&stored.0, stored.1)
}

/// Codes, block scales and tensor scale of one packed matrix.
pub(crate) fn packed(
    gpu: &mut RocmDeviceMemory,
    seed: u64,
    rows: u64,
    columns: u64,
) -> [Stored; 3] {
    let codes: Vec<u8> = lcg(seed, (rows * columns / 2) as usize, 127.0)
        .iter()
        .map(|v| (v.round() as i8) as u8)
        .collect();
    // Sign, exponent field 0 to 10 and mantissa of an E4M3 scale: never its NaN encoding.
    let scales: Vec<u8> = lcg(seed + 1, (rows * columns / 16) as usize, 87.0)
        .iter()
        .map(|v| (v.abs() as u8) | (u8::from(*v < 0.0) << 7))
        .collect();
    [
        store(gpu, &codes),
        store(gpu, &scales),
        store(gpu, &f32_bytes(&[0.01])),
    ]
}

pub(crate) fn packed_views(m: &[Stored; 3]) -> PackedMatrixViews<'_, Allocation> {
    PackedMatrixViews {
        codes: whole(&m[0]),
        block_scales: whole(&m[1]),
        tensor_scale: whole(&m[2]),
    }
}

/// The weights of one layer; `table` points at `experts`, which therefore live as long.
struct Layer {
    hidden: u64,
    router: Stored,
    linears: [(Stored, Stored); 3],
    logit: Stored,
    _experts: Vec<[[Stored; 3]; 2]>,
    table: PackedExpertTable<Allocation>,
}

fn layer(gpu: &mut RocmDeviceMemory, hidden: u64) -> Layer {
    let experts: Vec<_> = (0..CANDIDATES as u64)
        .map(|e| {
            [
                packed(gpu, 1000 + 10 * e, 2 * INTER, hidden),
                packed(gpu, 1005 + 10 * e, hidden, INTER),
            ]
        })
        .collect();
    let views: Vec<_> = experts
        .iter()
        .map(|[gate_up, down]| PackedExpertViews {
            gate_up: packed_views(gate_up),
            down: packed_views(down),
        })
        .collect();
    let Some(table) = ok(gpu.packed_expert_table(&views, hidden, INTER, TOP_K)) else {
        panic!("no device expert table for hidden {hidden}");
    };
    drop(views);
    let mut matrix = |seed, rows, columns| {
        let m = int8(seed, rows, columns);
        (store(gpu, &m.codes), store(gpu, &m.scales))
    };
    let linears = [
        matrix(50, SHARED, hidden),
        matrix(60, SHARED, hidden),
        matrix(70, hidden, SHARED),
    ];
    Layer {
        hidden,
        router: store(
            gpu,
            &bf16_bytes(&lcg(40, CANDIDATES * hidden as usize, 0.05)),
        ),
        linears,
        logit: store(gpu, &bf16_bytes(&lcg(80, hidden as usize, 0.02))),
        _experts: experts,
        table,
    }
}

/// The buffers every step of a run writes.
struct Buffers {
    logits: Allocation,
    selection: Allocation,
    /// Shared gate, up and gate logit, activations and routed sum, per row.
    rows: Vec<[Allocation; 5]>,
}

fn buffers(gpu: &mut RocmDeviceMemory, hidden: u64, rows: usize) -> Buffers {
    let count = rows as u64;
    Buffers {
        logits: zeros(gpu, count * CANDIDATES as u64 * 4),
        selection: zeros(gpu, count * TOP_K as u64 * 8),
        rows: (0..rows)
            .map(|_| {
                [
                    SHARED * 4,
                    SHARED * 4,
                    4,
                    TOP_K as u64 * INTER * 4,
                    hidden * 4,
                ]
                .map(|bytes| zeros(gpu, bytes))
            })
            .collect(),
    }
}

fn matrix<'a>(
    weights: &'a Stored,
    row_scales: Option<&'a Stored>,
    dtype: StoredDType,
) -> StoredMatrix<'a, Allocation> {
    StoredMatrix {
        weights: whole(weights),
        row_scales: row_scales.map(whole),
        dtype,
    }
}

/// One step through the merged call; whether the backend took it.
fn merged(
    gpu: &mut RocmDeviceMemory,
    layer: &Layer,
    inputs: &[Allocation],
    precision: ActivationPrecision,
    b: &mut Buffers,
    outputs: &mut [Allocation],
) -> bool {
    let hidden = layer.hidden;
    let [gate, up, down] = &layer.linears;
    let mut targets = RoutedMoeRowsMut {
        logits: view_mut(&mut b.logits, inputs.len() as u64 * CANDIDATES as u64 * 4),
        selection: view_mut(&mut b.selection, inputs.len() as u64 * TOP_K as u64 * 8),
        gates: Vec::new(),
        ups: Vec::new(),
        gate_logits: Vec::new(),
        activations: Vec::new(),
        outputs: Vec::new(),
    };
    for ([gate, up, logit, activation, _], output) in b.rows.iter_mut().zip(outputs) {
        targets.gates.push(view_mut(gate, SHARED * 4));
        targets.ups.push(view_mut(up, SHARED * 4));
        targets.gate_logits.push(view_mut(logit, 4));
        targets
            .activations
            .push(view_mut(activation, TOP_K as u64 * INTER * 4));
        targets.outputs.push(view_mut(output, hidden * 4));
    }
    let operands = RoutedMoeRows {
        inputs: inputs.iter().map(|x| view(x, hidden * 4)).collect(),
        hidden,
        intermediate: INTER,
        shared_width: SHARED,
        table: &layer.table,
        top_k: TOP_K,
        precision,
        router: matrix(&layer.router, None, StoredDType::Bf16),
        gate: matrix(&gate.0, Some(&gate.1), StoredDType::I8),
        up: matrix(&up.0, Some(&up.1), StoredDType::I8),
        logit: matrix(&layer.logit, None, StoredDType::Bf16),
        down: matrix(&down.0, Some(&down.1), StoredDType::I8),
    };
    ok(gpu.execute_routed_moe_rows(operands, targets))
}

fn linear<'a>(
    weights: &'a Stored,
    row_scales: Option<&'a Stored>,
    output: &'a mut Allocation,
    output_features: u64,
) -> SequentialLinearSegment<'a, Allocation> {
    SequentialLinearSegment {
        weights: whole(weights),
        row_scales: row_scales.map(whole),
        output_features,
        output: view_mut(output, output_features * 4),
    }
}

/// The same step as the separate calls the merged one stands for.
fn separate(
    gpu: &mut RocmDeviceMemory,
    layer: &Layer,
    inputs: &[Allocation],
    precision: ActivationPrecision,
    b: &mut Buffers,
    outputs: &mut [Allocation],
) {
    let hidden = layer.hidden;
    let xs: Vec<_> = inputs.iter().map(|x| view(x, hidden * 4)).collect();
    let [gate_w, up_w, down_w] = &layer.linears;
    let logit_bytes = inputs.len() as u64 * CANDIDATES as u64 * 4;
    ok(gpu.execute_sequential_linear_rows_joined(
        &xs,
        whole(&layer.router),
        None,
        hidden,
        CANDIDATES as u64,
        StoredDType::Bf16,
        precision,
        view_mut(&mut b.logits, logit_bytes),
    ));
    let (mut pairs, mut logits) = (Vec::new(), Vec::new());
    for [gate, up, logit, _, _] in &mut b.rows {
        pairs.push(linear(&gate_w.0, Some(&gate_w.1), gate, SHARED));
        pairs.push(linear(&up_w.0, Some(&up_w.1), up, SHARED));
        logits.push(linear(&layer.logit, None, logit, 1));
    }
    for (segments, dtype) in [
        (&mut pairs, StoredDType::I8),
        (&mut logits, StoredDType::Bf16),
    ] {
        ok(gpu.execute_sequential_linear_group_rows(&xs, segments, hidden, dtype, precision));
    }
    drop((pairs, logits));
    let (mut activations, mut sums) = (Vec::new(), Vec::new());
    for [_, _, _, activation, sum] in &mut b.rows {
        activations.push(view_mut(activation, TOP_K as u64 * INTER * 4));
        sums.push(view_mut(sum, hidden * 4));
    }
    ok(gpu.execute_routed_experts_rows(
        view(&b.logits, logit_bytes),
        &layer.table,
        TOP_K,
        &xs,
        hidden,
        INTER,
        precision,
        view_mut(&mut b.selection, inputs.len() as u64 * TOP_K as u64 * 8),
        &mut activations,
        &mut sums,
        None,
    ));
    drop((activations, sums));
    let column = |i: usize, bytes: u64| -> Vec<_> {
        b.rows.iter().map(|row| view(&row[i], bytes)).collect()
    };
    let mut ys: Vec<_> = outputs
        .iter_mut()
        .map(|y| view_mut(y, hidden * 4))
        .collect();
    ok(gpu.execute_glu_linear_gated_add_rows(
        &column(0, SHARED * 4),
        &column(1, SHARED * 4),
        whole(&down_w.0),
        Some(whole(&down_w.1)),
        SHARED,
        hidden,
        StoredDType::I8,
        precision,
        &column(4, hidden * 4),
        &column(2, 4),
        &mut ys,
    ));
}

/// The inputs of `STEPS` steps of `rows` rows.
fn inputs(gpu: &mut RocmDeviceMemory, hidden: u64, rows: usize) -> Vec<Vec<Allocation>> {
    (0..STEPS)
        .map(|step| {
            (0..rows)
                .map(|n| {
                    let seed = (200 + step * 10 + n) as u64;
                    upload(gpu, &f32_bytes(&lcg(seed, hidden as usize, 3.0)))
                })
                .collect()
        })
        .collect()
}

fn bits(gpu: &mut RocmDeviceMemory, outputs: &[Vec<Allocation>], hidden: u64) -> Vec<Vec<u32>> {
    outputs
        .iter()
        .flatten()
        .map(|y| {
            let values = read_f32(gpu, y, hidden as usize);
            assert!(values.iter().all(|v| v.is_finite()) && values.iter().any(|v| *v != 0.0));
            values.into_iter().map(f32::to_bits).collect()
        })
        .collect()
}

#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_merged_moe_rows_are_bit_identical_to_the_separate_calls() {
    let mut gpu = open_gpu();
    for hidden in [2048_u64, 1024] {
        let layer = layer(&mut gpu, hidden);
        for rows in 2..=MAX_ROUTED_MOE_ROWS {
            let xs = inputs(&mut gpu, hidden, rows);
            let mut scratch = buffers(&mut gpu, hidden, rows);
            for summation in SUMMATIONS {
                gpu.set_summation(summation);
                for precision in PRECISIONS {
                    let mut run = |merge: bool| {
                        let mut ys: Vec<Vec<_>> = (0..STEPS)
                            .map(|_| (0..rows).map(|_| zeros(&mut gpu, hidden * 4)).collect())
                            .collect();
                        let before = gpu.routed_moe_rows_engaged();
                        for (x, y) in xs.iter().zip(&mut ys) {
                            if merge {
                                assert!(merged(&mut gpu, &layer, x, precision, &mut scratch, y));
                            } else {
                                separate(&mut gpu, &layer, x, precision, &mut scratch, y);
                            }
                        }
                        let engaged = gpu.routed_moe_rows_engaged() - before;
                        (bits(&mut gpu, &ys, hidden), engaged)
                    };
                    let (want, none) = run(false);
                    let (got, all) = run(true);
                    let name = format!("{rows} rows of {hidden}, {precision:?} {summation:?}");
                    assert_eq!((none, all), (0, STEPS as u64), "{name}: merged steps");
                    for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                        let wrong = g.iter().zip(w).filter(|(g, w)| g != w).count();
                        assert_eq!(wrong, 0, "{name}: output {k}");
                    }
                }
            }
        }
    }
}

/// Outside its row range the backend declines and leaves the outputs alone.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_merged_moe_rows_decline_other_row_counts_untouched() {
    let mut gpu = open_gpu();
    let hidden = 2048;
    let layer = layer(&mut gpu, hidden);
    for rows in [1, MAX_ROUTED_MOE_ROWS + 1] {
        let x: Vec<_> = (0..rows)
            .map(|n| upload(&mut gpu, &f32_bytes(&lcg(n as u64, hidden as usize, 3.0))))
            .collect();
        let mut scratch = buffers(&mut gpu, hidden, rows);
        let mut ys: Vec<_> = (0..rows).map(|_| zeros(&mut gpu, hidden * 4)).collect();
        assert!(!merged(
            &mut gpu,
            &layer,
            &x,
            ActivationPrecision::Bf16,
            &mut scratch,
            &mut ys
        ));
        for y in &ys {
            let values = read_f32(&mut gpu, y, hidden as usize);
            assert!(values.iter().all(|v| v.to_bits() == 0));
        }
    }
}

/// Two rows open the side lane with the shared gate and up: that launch takes the lane kernel, which can wait for
/// the other lane unordered, and each row still has the bits it has alone. The launch counts are per process, so a
/// launch of the same kernel by a test running beside this one is counted too.
#[test]
#[ignore = "requires an accessible ROCm device and /dev/kfd"]
fn rocm_merged_moe_two_rows_take_the_lane_kernel_and_equal_each_row_alone() {
    let _launches = sequence_launches();
    let mut gpu = open_gpu();
    let hidden = 2048;
    let layer = layer(&mut gpu, hidden);
    let xs = inputs(&mut gpu, hidden, 2);
    let mut scratch = buffers(&mut gpu, hidden, 2);
    let mut single = buffers(&mut gpu, hidden, 1);
    for summation in SUMMATIONS {
        gpu.set_summation(summation);
        for precision in PRECISIONS {
            let name = format!("{precision:?} {summation:?}");
            let mut ys: Vec<Vec<_>> = (0..STEPS)
                .map(|_| (0..2).map(|_| zeros(&mut gpu, hidden * 4)).collect())
                .collect();
            let ((), count) = launches("lane_linear_group_rows", || {
                for (x, y) in xs.iter().zip(&mut ys) {
                    assert!(merged(&mut gpu, &layer, x, precision, &mut scratch, y));
                }
            });
            assert!(count >= STEPS as u64, "{name}: {count} lane launches");
            let got = bits(&mut gpu, &ys, hidden);
            let mut alone: Vec<Vec<_>> = (0..STEPS)
                .map(|_| (0..2).map(|_| zeros(&mut gpu, hidden * 4)).collect())
                .collect();
            for (x, y) in xs.iter().zip(&mut alone) {
                for (x, y) in x.chunks(1).zip(y.chunks_mut(1)) {
                    separate(&mut gpu, &layer, x, precision, &mut single, y);
                }
            }
            for (k, (g, w)) in got.iter().zip(&bits(&mut gpu, &alone, hidden)).enumerate() {
                let wrong = g.iter().zip(w).filter(|(g, w)| g != w).count();
                assert_eq!(wrong, 0, "{name}: output {k}");
            }
        }
    }
}
