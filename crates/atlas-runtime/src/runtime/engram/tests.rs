use atlas_backend::DeviceAllocationView;
use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_core::{ExecutionContext, ExecutionTraceId, Fp8BlockEdge, TokenId, TokenPosition};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::formats::{e4m3_lut, ue8m0_decode};
use atlas_testkit::backend::hyper_connection::values;
use atlas_testkit::engram_fixture::{
    CLASS_OF_TOKEN, EOS_TOKEN, EngramTiny, PAD_TOKEN, engram_tiny, engram_tiny_with_blocks,
};
use atlas_testkit::ok;

use super::rows::{decode_e4m3, decode_e8m0};
use crate::runtime::{Runtime, SchedulerActionOutcome, Tier};
use crate::{
    ActivationStoreCapacity, DeviceStoreCapacity, EngramError, HostStoreCapacity, OperationInput,
    PreparationMeasurements, RuntimeDeviceCapacity, RuntimeError, TokenExecution,
};

type Rt = Runtime<ReferenceDeviceMemory>;

/// Eos and pad inside the text, repeated tokens, and tokens of a shared class.
const TOKENS: [u32; 14] = [
    5, 9, EOS_TOKEN, 3, 8, PAD_TOKEN, 7, 7, 7, 7, EOS_TOKEN, EOS_TOKEN, 12, 4,
];

fn without_classes(tiny: &EngramTiny, activations: u64) -> Rt {
    let index = tiny.index();
    ok(Runtime::new(
        tiny.plan(&index),
        index,
        HostStoreCapacity::new(1 << 26),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(1 << 26),
            ActivationStoreCapacity::new(activations),
        )),
        ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
}

fn runtime(tiny: &EngramTiny, activations: u64) -> Rt {
    ok(without_classes(tiny, activations).with_token_classes(CLASS_OF_TOKEN.to_vec()))
}

fn positions(tokens: &[u32]) -> Vec<(u64, TokenId)> {
    (0..)
        .zip(tokens.iter().map(|token| TokenId::new(u64::from(*token))))
        .collect()
}

fn context((position, token): (u64, TokenId)) -> ExecutionContext {
    ExecutionContext::new(
        ExecutionTraceId::new(1),
        token,
        TokenPosition::new(position),
    )
}

fn streams_of(tiny: &EngramTiny, position: u64) -> Vec<f32> {
    let args = &tiny.base.args;
    values(77 + position, args.hc_mult * args.dim, 2.0)
}

/// Runs one Engram operation on made-up streams and returns the new streams.
fn step(runtime: &mut Rt, tiny: &EngramTiny, operation: usize, at: (u64, TokenId)) -> Vec<f32> {
    let execution = context(at);
    let mut measured = PreparationMeasurements::default();
    let group = runtime.plan.operations()[operation]
        .required_weight_groups()
        .next();
    let Some(group) = group else {
        panic!("the operation has no weights");
    };
    for tier in [Tier::Host, Tier::Device] {
        ok(runtime.ensure_weight_group(tier, group, operation, execution, &mut measured));
    }
    let args = &tiny.base.args;
    let shape = vec![args.hc_mult as u64, args.dim as u64];
    let bytes: Vec<u8> = streams_of(tiny, at.0)
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let table = tiny_table(runtime, operation);
    let input =
        ok(runtime.upload_engram_rows(operation, execution, table, shape, &bytes, &mut measured));
    let mut token = TokenExecution::new(execution);
    let outcome = ok(runtime.execute_engram(
        operation,
        OperationInput::Activation {
            execution,
            activation: input,
        },
        &mut token,
    ));
    let _ = token.finish();
    let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
        panic!("unexpected outcome {outcome:?}");
    };
    let mut found = vec![0.0; bytes.len() / 4];
    let view = ok(
        crate::runtime::hyper_connection_execution::stream_rows_view(
            &runtime.activation_store,
            operation,
            activation,
            args.hc_mult as u64,
            args.dim as u64,
        ),
    );
    let view = ok(DeviceAllocationView::new(
        view.allocation(),
        view.offset(),
        bytes.len() as u64,
    ));
    ok(atlas_backend::BoundedF32ReadbackBackend::read_f32_slice(
        &mut runtime.device_memory,
        view,
        &mut found,
    ));
    ok(runtime.evict_activation(input));
    ok(runtime.evict_activation(activation));
    found
}

fn tiny_table(runtime: &Rt, operation: usize) -> atlas_core::TensorId {
    match runtime.engram_plan(operation) {
        Some(plan) => plan.table(),
        None => panic!("operation {operation} is no Engram layer"),
    }
}

/// The oracle's streams for the newest of `text`.
fn expected(tiny: &EngramTiny, layer: usize, text: &[u32]) -> Vec<u32> {
    let rows = tiny.looked_up(layer, text);
    let state = streams_of(tiny, text.len() as u64 - 1);
    let (_, next) = tiny.layers[layer]
        .module
        .apply(&state, &rows, NumericsMode::F32);
    bits(&next)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn every_code_has_the_value_the_oracle_gives_it() {
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for code in 0..=u8::MAX {
        let value = decode_e4m3(code);
        assert!(same(value, e4m3_lut()[usize::from(code)]), "E4M3 {code}");
        assert!(same(decode_e8m0(code), ue8m0_decode(code)), "E8M0 {code}");
    }
}

#[test]
fn a_chunk_and_single_tokens_give_the_oracles_streams() {
    for edge in [Fp8BlockEdge::Edge32, Fp8BlockEdge::Edge128] {
        chunks_give_the_oracles_streams(&engram_tiny_with_blocks(0x5eed_adab, edge));
    }
}

fn chunks_give_the_oracles_streams(tiny: &EngramTiny) {
    let positions = positions(&TOKENS);
    // The small capacity has room for only a few positions per upload.
    for (chunk, activations) in [
        (TOKENS.len(), 1 << 20),
        (TOKENS.len(), 40_000),
        (1, 1 << 20),
    ] {
        let mut runtime = runtime(tiny, activations);
        let operations = runtime.engram.operations.clone();
        assert_eq!(operations.len(), 2);
        let mut widest = 0;
        for chunk in positions.chunks(chunk) {
            ok(runtime.start_engram_reads(chunk));
            assert_eq!(runtime.engram.pending.len(), 2 * chunk.len());
            for (layer, operation) in operations.iter().enumerate() {
                for at in chunk {
                    let found = step(&mut runtime, tiny, *operation, *at);
                    // The last position of an upload has already released it.
                    let rows = runtime.engram.uploaded.get(operation);
                    widest = widest.max(rows.map_or(1, |rows| rows.count));
                    let position = at.0 as usize;
                    assert_eq!(
                        bits(&found),
                        expected(tiny, layer, &TOKENS[..=position]),
                        "layer {layer} position {position} chunk {}",
                        chunk.len()
                    );
                }
            }
            assert!(runtime.engram.pending.is_empty());
            assert!(runtime.engram.uploaded.is_empty());
            assert_eq!(runtime.activation_store.resident_bytes(), 0);
        }
        assert!(widest <= chunk as u64);
        assert_eq!(widest > 1, chunk > 1, "{widest} positions in one upload");
        assert_eq!(widest < chunk as u64, activations == 40_000);
    }
}

#[test]
fn tokens_without_a_class_or_a_past_are_refused() {
    let tiny = engram_tiny(0x5eed_adab);
    let refusal = |result: Result<(), RuntimeError>| match result {
        Err(RuntimeError::Engram(error)) => error,
        other => panic!("expected an Engram error, received {other:?}"),
    };
    let mut unset = without_classes(&tiny, 1 << 20);
    assert_eq!(
        refusal(unset.start_engram_reads(&positions(&[3]))),
        EngramError::MissingTokenClasses
    );
    let mut wide = CLASS_OF_TOKEN.to_vec();
    wide[4] = 13;
    assert_eq!(
        refusal(
            without_classes(&tiny, 1 << 20)
                .with_token_classes(wide)
                .map(|_| ())
        ),
        EngramError::ClassOutOfRange {
            class: 13,
            classes: 13
        }
    );
    let mut runtime = runtime(&tiny, 1 << 20);
    assert_eq!(
        refusal(runtime.start_engram_reads(&positions(&[16]))),
        EngramError::UnknownToken { token: 16 }
    );
    assert_eq!(
        refusal(runtime.start_engram_reads(&[(2, TokenId::new(3))])),
        EngramError::MissingHistory {
            position: 2,
            known: 0
        }
    );
    let operation = runtime.engram.operations[0];
    let mut measured = PreparationMeasurements::default();
    assert_eq!(
        refusal(runtime.ensure_engram_rows(
            operation,
            context((0, TokenId::new(3))),
            &mut measured
        )),
        EngramError::RowsNotStarted {
            operation,
            position: 0
        }
    );
}

#[test]
fn another_token_at_a_position_replaces_the_text_behind_it() {
    let tiny = engram_tiny(0x5eed_adab);
    let mut runtime = runtime(&tiny, 1 << 20);
    ok(runtime.restart_engram_history(&[TokenId::new(9), TokenId::new(3), TokenId::new(6)]));
    ok(runtime.start_engram_reads(&[(0, TokenId::new(5))]));
    assert_eq!(runtime.engram.history, [5]);
    assert_eq!(runtime.engram.pending.len(), 2);
    ok(runtime.release_engram_rows());
    assert!(runtime.engram.pending.is_empty());
}

#[test]
fn rows_uploaded_for_a_replaced_token_are_read_again() {
    let tiny = engram_tiny(0x5eed_adab);
    let mut runtime = runtime(&tiny, 1 << 20);
    let operation = runtime.engram.operations[0];
    let old = [5, 9, 3, 6];
    let new = [5, 9, 4, 6];
    ok(runtime.start_engram_reads(&positions(&old)));
    // The first position uploads the rows of all four.
    step(&mut runtime, &tiny, operation, positions(&old)[0]);
    assert_eq!(runtime.engram.uploaded.len(), 1);
    ok(runtime.start_engram_reads(&positions(&new)[2..]));
    assert!(runtime.engram.uploaded.is_empty());
    assert_eq!(runtime.activation_store.resident_bytes(), 0);
    for position in 2..4 {
        let found = step(&mut runtime, &tiny, operation, positions(&new)[position]);
        let wanted = expected(&tiny, 0, &new[..=position]);
        assert_eq!(bits(&found), wanted, "position {position}");
        assert_ne!(wanted, expected(&tiny, 0, &old[..=position]));
    }
}
