//! The Engram projection and gated add against the oracle's `Engram`.

use atlas_backend::*;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::StoredDType;
use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::{
    engram::Engram,
    matrix::{QuantFormat, QuantMatrix},
};
use atlas_oracle::formats::e4m3_encode;
use atlas_testkit::{backend::hyper_connection::values, ok};

type Allocation = <ReferenceDeviceMemory as DeviceMemoryBackend>::Allocation;

const STREAMS: usize = 4;
/// One summation block, so the blocked sums of the backend are the plain sums
/// of the oracle.
const HIDDEN: usize = 128;
const ROWS: usize = 6 * 64;

fn upload(memory: &mut ReferenceDeviceMemory, bytes: &[u8]) -> Allocation {
    let mut allocation = ok(memory.allocate_device_bytes(bytes.len() as u64));
    ok(memory.populate_device_allocation_from_host(&mut allocation, 0, bytes));
    allocation
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn whole(allocation: &Allocation) -> DeviceAllocationView<'_, Allocation> {
    ok(DeviceAllocationView::new(
        allocation,
        0,
        allocation.byte_len(),
    ))
}

fn whole_mut(allocation: &mut Allocation) -> DeviceAllocationViewMut<'_, Allocation> {
    let bytes = allocation.byte_len();
    ok(DeviceAllocationViewMut::new(allocation, 0, bytes))
}

fn read(memory: &ReferenceDeviceMemory, allocation: &Allocation) -> Vec<f32> {
    let bytes = ok(memory.read_allocation_bytes(allocation, 0, allocation.byte_len()));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}

/// `count` picks of `choices`.
fn picks(seed: u64, count: usize, choices: &[f32]) -> Vec<f32> {
    values(seed, count, 1.0)
        .into_iter()
        .map(|unit| choices[((unit + 1.0) / 2.0 * choices.len() as f32) as usize])
        .collect()
}

/// The oracle's module with one scale per 128 x 128 codes, spelled out as the
/// 32 x 32 blocks it knows. The products are sums of small multiples of one
/// power of two, exact in any order.
fn module(epsilon: f32) -> (Engram, Vec<u8>) {
    let out = (STREAMS + 1) * HIDDEN;
    let codes = picks(11, out * ROWS, &[-2.0, -1.0, 0.0, 1.0, 1.5]);
    let (wide_rows, wide_columns) = (out / 128, ROWS / 128);
    let wide: Vec<u8> = (0..wide_rows * wide_columns)
        .map(|block| 119 + (block % 3) as u8)
        .collect();
    let scales = (0..out / 32)
        .flat_map(|row| (0..ROWS / 32).map(move |column| (row / 4, column / 4)))
        .map(|(row, column)| wide[row * wide_columns + column])
        .collect();
    let engram = Engram {
        wkv: QuantMatrix {
            format: QuantFormat::Fp8,
            out,
            inp: ROWS,
            codes: codes.into_iter().map(e4m3_encode).collect(),
            scales,
        },
        q_weight: values(12, STREAMS * HIDDEN, 1.5),
        k_weight: values(13, STREAMS * HIDDEN, 1.5),
        dim: HIDDEN,
        norm_eps: epsilon,
    };
    (engram, wide)
}

fn projection(
    memory: &mut ReferenceDeviceMemory,
    engram: &Engram,
    wide: &[u8],
    rows: &[f32],
) -> Allocation {
    let g = ok(BlockScaledFp8Geometry::new(
        ROWS as u64,
        engram.wkv.out as u64,
    ));
    let input = upload(memory, &f32_bytes(rows));
    let (codes, scales) = (upload(memory, &engram.wkv.codes), upload(memory, wide));
    let mut projected = ok(memory.allocate_device_bytes(g.output_bytes()));
    ok(memory.execute_block_scaled_fp8_linear_to_f32(
        whole(&input),
        whole(&codes),
        whole(&scales),
        g,
        whole_mut(&mut projected),
    ));
    projected
}

/// How the gate gets its two weights.
#[derive(Clone, Copy)]
enum Weights {
    Apart,
    /// Their product, as GGUF files store it.
    Folded,
}

fn gated(
    memory: &mut ReferenceDeviceMemory,
    engram: &Engram,
    state: &[f32],
    projected: &Allocation,
    weights: Weights,
) -> Vec<f32> {
    let g = ok(EngramGateGeometry::new(
        STREAMS as u64,
        HIDDEN as u64,
        engram.norm_eps,
        StoredDType::F32,
    ));
    let streams = upload(memory, &f32_bytes(state));
    let query = match weights {
        Weights::Apart => engram.q_weight.clone(),
        Weights::Folded => (engram.q_weight.iter().zip(&engram.k_weight))
            .map(|(q, k)| q * k)
            .collect(),
    };
    let query = upload(memory, &f32_bytes(&query));
    let key = upload(memory, &f32_bytes(&engram.k_weight));
    let mut output = ok(memory.allocate_device_bytes(g.stream_bytes()));
    ok(memory.execute_engram_gate(
        EngramGateInputs {
            streams: whole(&streams),
            projected: whole(projected),
            query_weight: whole(&query),
            key_weight: match weights {
                Weights::Apart => Some(whole(&key)),
                Weights::Folded => None,
            },
        },
        g,
        whole_mut(&mut output),
    ));
    read(memory, &output)
}

fn assert_same_bits(found: &[f32], expected: &[f32], name: &str) {
    assert_eq!(found.len(), expected.len(), "{name}");
    for (index, (a, b)) in found.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}[{index}]: {a} and {b}");
    }
}

#[test]
fn projection_and_gate_are_bit_equal_to_the_oracle() {
    let mut memory = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    for (seed, amplitude, epsilon) in [(21, 2.0, 1e-20), (22, 0.01, 1e-5), (23, 0.0, 1e-6)] {
        let (engram, wide) = module(epsilon);
        let rows = picks(seed, ROWS, &[-1.0, -0.5, 0.0, 0.5, 1.0]);
        let state = values(seed + 10, STREAMS * HIDDEN, amplitude);
        let (gates, expected) = engram.apply(&state, &rows, NumericsMode::F32);
        assert_eq!(gates.len(), STREAMS);
        let projected = projection(&mut memory, &engram, &wide, &rows);
        assert_same_bits(
            &read(&memory, &projected),
            &engram.wkv.product(&rows, NumericsMode::F32),
            "projection",
        );
        for weights in [Weights::Apart, Weights::Folded] {
            let found = gated(&mut memory, &engram, &state, &projected, weights);
            assert_same_bits(&found, &expected, "streams");
        }
    }
}

#[test]
fn every_input_of_the_gate_changes_the_result() {
    let mut memory = ReferenceDeviceMemory::with_reported_capacity(1 << 24);
    let (engram, wide) = module(1e-5);
    let rows = picks(21, ROWS, &[-1.0, -0.5, 0.0, 0.5, 1.0]);
    let state = values(31, STREAMS * HIDDEN, 2.0);
    let projected = projection(&mut memory, &engram, &wide, &rows);
    let right = gated(&mut memory, &engram, &state, &projected, Weights::Apart);
    let changes: [fn(&mut Engram); 3] = [
        |engram| engram.q_weight[0] += 1.0,
        |engram| engram.k_weight[HIDDEN] += 1.0,
        |engram| engram.norm_eps = 1.0,
    ];
    for change in changes {
        let mut other = engram.clone();
        change(&mut other);
        let found = gated(&mut memory, &other, &state, &projected, Weights::Apart);
        assert_ne!(found, right);
    }
}

#[test]
fn malformed_gates_are_refused() {
    let new = |streams, hidden, epsilon, dtype| {
        EngramGateGeometry::new(streams, hidden, epsilon, dtype).is_err()
    };
    assert!(new(0, 32, 1e-6, StoredDType::F32));
    assert!(new(2, 0, 1e-6, StoredDType::F32));
    assert!(new(2, 32, 0.0, StoredDType::F32));
    assert!(new(2, 32, 1e-6, StoredDType::I8));
    assert!(new(u64::MAX, 2, 1e-6, StoredDType::F32));

    let mut memory = ReferenceDeviceMemory::with_reported_capacity(1 << 20);
    let g = ok(EngramGateGeometry::new(2, 32, 1e-6, StoredDType::Bf16));
    let streams = upload(&mut memory, &[0; 256]);
    let keys_without_the_value = upload(&mut memory, &[0; 256]);
    let weight = upload(&mut memory, &[0; 128]);
    let mut output = upload(&mut memory, &[0; 256]);
    let result = memory.execute_engram_gate(
        EngramGateInputs {
            streams: whole(&streams),
            projected: whole(&keys_without_the_value),
            query_weight: whole(&weight),
            key_weight: Some(whole(&weight)),
        },
        g,
        whole_mut(&mut output),
    );
    assert!(matches!(
        result,
        Err(BackendError::NumericalSpan {
            operand: NumericalOperand::Input,
            expected: 384,
            actual: 256,
        })
    ));
}
