//! One expert over more rows than one product takes, and the sums the pieces
//! are added to.

use atlas_backend::DeviceMemoryBackend;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionTraceId, TokenId, TokenPosition};
use atlas_testkit::ok;

use super::grouped_buffers::{GroupShape, SliceBuffers};
use super::grouped_tests::{AMPLE, Rt};
use super::*;
use crate::WeightEvictionPolicy;
use crate::runtime::weight_eviction::Tier;
use crate::runtime::weight_eviction::kept_tests::Tiny;

/// One full piece and a short one.
const ROWS: usize = 70;

fn context() -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(3),
        TokenPosition::new(0),
    )
}

fn write(runtime: &mut Rt, target: ActivationId, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|one| one.to_le_bytes()).collect();
    let memory = &mut runtime.device_memory;
    let written = runtime
        .activation_store
        .write_in_place(target, |_, allocation, span| {
            memory.populate_device_allocation_from_host(allocation, span.offset(), &bytes)
        });
    ok(ok(written));
}

/// The sum of every row, as bits.
fn sums(runtime: &Rt, buffers: &SliceBuffers) -> Vec<Vec<u32>> {
    let Some(sums) = runtime.activation_store.activation(buffers.sums) else {
        panic!("the sums are gone");
    };
    let allocation = sums.allocations()[0].allocation();
    let row = buffers.shape.hidden * 4;
    let memory: &ReferenceDeviceMemory = &runtime.device_memory;
    let bytes = ok(memory.read_allocation_bytes(allocation, 0, buffers.rows * row));
    let (values, _) = bytes.as_chunks::<4>();
    let bits: Vec<u32> = values.iter().map(|one| u32::from_le_bytes(*one)).collect();
    bits.chunks(buffers.shape.hidden as usize)
        .map(<[u32]>::to_vec)
        .collect()
}

struct Opened {
    runtime: Rt,
    op: usize,
    expert: WeightGroupId,
    buffers: SliceBuffers,
}

/// A runtime with one expert on the device and a slice of `ROWS` inputs that
/// all differ.
fn open(tiny: &Tiny) -> Opened {
    let policy = WeightEvictionPolicy::DecayedFrequency;
    let mut runtime = tiny.open_with([AMPLE, AMPLE], 1 << 24, policy);
    let operations = runtime.plan().operations().iter().enumerate();
    let mut routed = operations.filter_map(|(op, one)| Some((op, one.routed_weight_groups()?)));
    let (op, expert) = match routed.next().map(|(op, one)| (op, one.candidates().next())) {
        Some((op, Some(expert))) => (op, expert),
        _ => panic!("no routed operation"),
    };
    let plan = runtime.plan().operations()[op].expert_execution();
    let shape = match plan.and_then(|plan| GroupShape::new(plan, runtime.qat_mode())) {
        Some(value) => value,
        None => panic!("the plan has no grouped form"),
    };
    for tier in [Tier::Host, Tier::Device] {
        let mut measured = crate::PreparationMeasurements::default();
        ok(runtime.ensure_weight_group(tier, expert, op, context(), &mut measured));
    }
    let (mut owned, mut m) = (Vec::new(), ExpertMeasurements::default());
    let at = (op, context());
    let values: Vec<f32> = (0..ROWS * shape.hidden as usize)
        .map(|index| ((index * 37 + 11) % 1009) as f32 / 500.0 - 1.0)
        .collect();
    let count = values.len() as u64;
    let gathered = ok(runtime.allocate_values(at, Some(count), &mut owned, &mut m));
    write(&mut runtime, gathered, &values);
    let input = match shape.block {
        Some(block) => {
            let width = Some(count + count / block);
            let quantized = ok(runtime.allocate_values(at, width, &mut owned, &mut m));
            ok(runtime.quantize_block(op, shape, gathered, count, quantized, &mut m));
            quantized
        }
        None => gathered,
    };
    let buffers = ok(runtime.allocate_slice(at, shape, input, ROWS, &mut owned, &mut m));
    Opened {
        runtime,
        op,
        expert,
        buffers,
    }
}

fn run(opened: &mut Opened, picks: &[(u32, Option<f32>)], begun: &mut [bool]) {
    let mut m = ExpertMeasurements::default();
    let (at, buffers) = ((opened.op, opened.expert), &opened.buffers);
    match opened.runtime.run_expert(at, buffers, picks, begun, &mut m) {
        Ok(()) => {}
        Err((row, error)) => panic!("row {row}: {error}"),
    }
}

/// Row 40 is left out, so rows and their places in a piece differ, and every
/// row has a weight of its own.
#[test]
fn more_rows_than_a_piece_equal_the_rows_by_themselves() {
    for tiny in Tiny::all() {
        for shared in [false, true] {
            let picks: Vec<(u32, Option<f32>)> = (0..ROWS as u32)
                .filter(|row| *row != 40)
                .map(|row| (row, (!shared).then_some(0.1 + row as f32 / 64.0)))
                .collect();
            let results = [picks.len(), 1].map(|together| {
                let mut opened = open(&tiny);
                let untouched =
                    vec![f32::from_bits(0x7fc0_1234); opened.buffers.shape.hidden as usize];
                let whole = untouched.repeat(ROWS);
                let target = opened.buffers.sums;
                write(&mut opened.runtime, target, &whole);
                let mut begun = [false; ROWS];
                for part in picks.chunks(together) {
                    run(&mut opened, part, &mut begun);
                }
                assert!((0..ROWS).all(|row| begun[row] == (row != 40)));
                let sums = sums(&opened.runtime, &opened.buffers);
                assert!(sums[40].iter().all(|bits| *bits == 0x7fc0_1234));
                sums
            });
            assert_eq!(results[0], results[1], "{}, shared {shared}", tiny.name());
            assert_ne!(results[0][0], results[0][1], "rows cannot be told apart");
        }
    }
}

/// Adding to zero would turn -0.0 into 0.0 and adding to what the memory held
/// before would keep it.
#[test]
fn the_first_contribution_of_a_row_is_copied_and_the_next_ones_are_added() {
    let mut opened = open(&Tiny::all()[0]);
    let hidden = opened.buffers.shape.hidden as usize;
    let (sums_id, down) = (opened.buffers.sums, opened.buffers.down);
    write(&mut opened.runtime, sums_id, &vec![5.0; ROWS * hidden]);
    let mut begun = [false; ROWS];
    let mut add = |opened: &mut Opened, rows: &[u32], value: f32| {
        write(&mut opened.runtime, down, &vec![value; rows.len() * hidden]);
        let mut m = ExpertMeasurements::default();
        let (op, buffers) = (opened.op, &opened.buffers);
        ok(opened
            .runtime
            .add_to_sums(op, buffers, down, rows, &mut begun, &mut m));
    };
    add(&mut opened, &[1, 3], -0.0);
    add(&mut opened, &[2, 3], 1.5);
    add(&mut opened, &[2], 0.25);
    let sums = sums(&opened.runtime, &opened.buffers);
    for (row, expected) in [(0, 5.0_f32), (1, -0.0), (2, 1.75), (3, 1.5), (4, 5.0)] {
        assert!(
            sums[row].iter().all(|bits| *bits == expected.to_bits()),
            "row {row}"
        );
    }
}
