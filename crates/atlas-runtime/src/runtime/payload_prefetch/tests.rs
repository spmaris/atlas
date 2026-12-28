use std::sync::{Arc, mpsc::channel};

use atlas_checkpoint::{CheckpointIndex, CheckpointSource, PayloadBuffer};
use atlas_core::{ExecutionContext, ExecutionTraceId, TokenId, TokenPosition};
use tempfile::TempDir;

use super::*;
use crate::runtime::embedding_rows::EmbeddingRowCache;
use crate::runtime::payload_buffer_pool::PayloadBufferPool;
use crate::runtime::payload_readers::PayloadReaders;

const LENGTH: usize = 100;

fn require_ok<T, E: std::fmt::Debug>(result: Result<T, E>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("unexpected error: {error:?}"),
    }
}

fn fixture() -> (TempDir, Arc<CheckpointIndex>) {
    let directory = require_ok(tempfile::tempdir());
    let header = format!(
        "{{\"t\":{{\"dtype\":\"U8\",\"shape\":[{LENGTH}],\"data_offsets\":[0,{LENGTH}]}}}}"
    );
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    file.extend_from_slice(&[7_u8; LENGTH]);
    let path = directory.path().join("m.safetensors");
    require_ok(std::fs::write(&path, file));
    let index = require_ok(CheckpointIndex::open(CheckpointSource::SingleFile(path)));
    (directory, Arc::new(index))
}

fn read_of(index: &CheckpointIndex) -> PayloadRead {
    index.read_tensor_payload_exact_timed("t", LENGTH as u64)
}

fn group(value: u64) -> WeightGroupId {
    WeightGroupId::new(value)
}

fn present(slots: &VecDeque<Option<PayloadRead>>) -> Vec<bool> {
    slots.iter().map(Option::is_some).collect()
}

#[test]
fn a_group_is_taken_while_a_later_group_has_not_replied() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 2), (group(2), 1)],
            3,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((1, Some(read_of(&index)))));
    require_ok(reply.send((0, Some(read_of(&index)))));
    let first = prefetch.take_group(group(1));
    assert_eq!(present(&first), vec![true, true]);
    assert!(prefetch.in_flight.is_some());

    require_ok(reply.send((2, Some(read_of(&index)))));
    drop(reply);
    let second = prefetch.take_group(group(2));
    assert_eq!(present(&second), vec![true]);
    assert!(prefetch.in_flight.is_none());
    assert!(prefetch.take_group(group(2)).is_empty());
}

#[test]
fn replies_of_later_groups_are_kept_when_they_arrive_first() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 1), (group(2), 1)],
            2,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((1, Some(read_of(&index)))));
    require_ok(reply.send((0, Some(read_of(&index)))));
    assert_eq!(present(&prefetch.take_group(group(1))), vec![true]);
    assert_eq!(present(&prefetch.take_group(group(2))), vec![true]);
    drop(reply);
}

#[test]
fn a_disconnected_channel_leaves_the_missing_slots_empty() {
    let (_directory, index) = fixture();
    let (reply, results) = channel();
    let mut prefetch = PayloadPrefetch {
        in_flight: Some(InFlight::new(
            results,
            vec![(group(1), 2), (group(2), 1)],
            3,
        )),
        ..PayloadPrefetch::default()
    };
    require_ok(reply.send((0, Some(read_of(&index)))));
    drop(reply);
    assert_eq!(present(&prefetch.take_group(group(1))), vec![true, false]);
    assert_eq!(present(&prefetch.take_group(group(2))), vec![false]);
}

#[test]
fn clearing_after_a_partial_take_returns_the_other_buffers_to_the_pool() {
    let (_directory, index) = fixture();
    let capacity = match read_of(&index) {
        Ok((payload, _)) => payload.into_buffer().capacity(),
        Err(error) => panic!("unexpected error: {error:?}"),
    };
    let (reply, results) = channel();
    let mut source = PayloadSource {
        checkpoint: Arc::clone(&index),
        prefetch: PayloadPrefetch {
            in_flight: Some(InFlight::new(
                results,
                vec![(group(1), 1), (group(2), 1), (group(3), 1)],
                3,
            )),
            ..PayloadPrefetch::default()
        },
        readers: PayloadReaders::new(Arc::clone(&index)),
        pool: PayloadBufferPool::with_cap(10 * capacity),
        reads: crate::runtime::qwen4::ReadStore::default(),
        embedding_rows: EmbeddingRowCache::default(),
    };
    for position in 0..3 {
        require_ok(reply.send((position, Some(read_of(&index)))));
    }
    drop(reply);
    assert_eq!(present(&source.prefetch.take_group(group(1))), vec![true]);
    source.clear_prefetch();
    assert_eq!(source.pool.bytes(), 2 * capacity);
    assert!(source.prefetch.in_flight.is_none());
    assert!(source.prefetch.take_group(group(2)).is_empty());
}

#[test]
fn ending_retention_returns_every_held_batch_to_the_pool() {
    let (_directory, index) = fixture();
    let capacity = match read_of(&index) {
        Ok((payload, _)) => payload.into_buffer().capacity(),
        Err(error) => panic!("unexpected error: {error:?}"),
    };
    let (early_reply, early) = channel();
    let (late_reply, late) = channel();
    let mut source = PayloadSource {
        checkpoint: Arc::clone(&index),
        prefetch: PayloadPrefetch {
            earlier: vec![InFlight::new(early, vec![(group(1), 1), (group(2), 1)], 2)],
            in_flight: Some(InFlight::new(late, vec![(group(3), 1)], 1)),
            ..PayloadPrefetch::default()
        },
        readers: PayloadReaders::new(Arc::clone(&index)),
        pool: PayloadBufferPool::with_cap(10 * capacity),
        reads: crate::runtime::qwen4::ReadStore::default(),
        embedding_rows: EmbeddingRowCache::default(),
    };
    source.retain_prefetch(true);
    for position in 0..2 {
        require_ok(early_reply.send((position, Some(read_of(&index)))));
    }
    require_ok(late_reply.send((0, Some(read_of(&index)))));
    drop((early_reply, late_reply));
    assert_eq!(source.prefetch.pending().count(), 3);
    source.finish_prefetch();
    assert_eq!(source.prefetch.pending().count(), 3);
    assert_eq!(present(&source.prefetch.take_group(group(2))), vec![true]);
    source.retain_prefetch(false);
    assert_eq!(source.prefetch.pending().count(), 0);
    assert!(source.prefetch.earlier.is_empty());
    assert!(source.prefetch.in_flight.is_none());
    assert_eq!(source.pool.bytes(), 2 * capacity);
}

/// Payload reads of one expert: three from GGUF, six from safetensors.
#[test]
fn an_expert_of_a_gguf_is_three_reads() {
    use atlas_testkit::{
        deepseek_adapter_fixture::adapter_tiny, deepseek_gguf_fixture::DenseStorage,
    };

    let tiny = adapter_tiny(1);
    let index = tiny.index();
    let plan = tiny.plan(&index);
    let gguf = tiny.as_gguf(DenseStorage::Bf16, 1);
    for ((index, plan), reads) in [((index, plan), 6), (gguf.load(), 3)] {
        let mut groups = require_ok(build_expected_groups(&plan));
        mark_shared_ranges(&mut groups, &index);
        let mut experts = 0;
        for group in groups.values() {
            let companions = group.tensors.iter().filter(|t| t.shares_range_with_next);
            if matches!(group.kind, WeightGroupKind::Expert { .. }) {
                experts += 1;
                assert_eq!(group.tensors.len() - companions.count(), reads);
            } else {
                assert_eq!(companions.count(), 0);
            }
        }
        assert_eq!(experts, 24);
    }
}

type TinyRuntime = Runtime<atlas_backend_cpu::ReferenceDeviceMemory>;

/// The tiny V4 model and the experts of its first routed layer.
fn tiny_layer(limit: u64) -> (TinyRuntime, Vec<WeightGroupId>, u64) {
    tiny_layer_in(1 << 26, limit)
}

fn tiny_layer_in(host_bytes: u64, limit: u64) -> (TinyRuntime, Vec<WeightGroupId>, u64) {
    use crate::{
        ActivationStoreCapacity, DeviceStoreCapacity, HostStoreCapacity, KvCacheStoreCapacity,
        RuntimeDeviceCapacity,
    };

    let tiny = atlas_testkit::deepseek_adapter_fixture::adapter_tiny(1);
    let index = tiny.index();
    let runtime = require_ok(Runtime::new(
        tiny.plan(&index),
        index,
        HostStoreCapacity::new(host_bytes),
        require_ok(
            require_ok(RuntimeDeviceCapacity::new(
                DeviceStoreCapacity::new(1 << 26),
                ActivationStoreCapacity::new(1 << 20),
            ))
            .with_kv_caches(KvCacheStoreCapacity::new(1 << 20)),
        ),
        atlas_backend_cpu::ReferenceDeviceMemory::with_reported_capacity(1 << 28),
    ))
    .with_read_ahead_bytes(limit);
    let experts: Vec<WeightGroupId> = runtime
        .plan
        .operations()
        .iter()
        .find_map(|operation| operation.routed_weight_groups())
        .map(|routed| routed.candidates().collect())
        .unwrap_or_default();
    assert!(experts.len() > 4);
    let expert = runtime.weights.expected_groups[&experts[0]].byte_len;
    (runtime, experts, expert)
}

fn held(runtime: &TinyRuntime) -> u64 {
    let pending = runtime.payloads.prefetch.pending();
    pending
        .map(|group| runtime.weights.expected_groups[&group].byte_len)
        .sum()
}

fn claim(runtime: &mut TinyRuntime, group: WeightGroupId) -> VecDeque<Option<PayloadRead>> {
    runtime.payloads.claim_read_ahead(&runtime.weights, group)
}

/// A whole layer asked for at once, claimed in the order of the walk: every
/// read arrives and what lies beside the store stays within the limit, or
/// within one expert if the limit is smaller than that.
#[test]
fn read_ahead_of_a_whole_layer_stays_within_its_limit() {
    let (_, _, expert) = tiny_layer(0);
    for (limit, most) in [
        (0, 1),
        (expert - 1, 1),
        (expert, 1),
        (3 * expert, 3),
        (u64::MAX, u64::MAX),
    ] {
        let (mut runtime, experts, _) = tiny_layer(limit);
        let most = most.min(experts.len() as u64) * expert;
        runtime.payloads.retain_prefetch(true);
        runtime.prefetch_group_payloads(&experts);
        for (claimed, group) in experts.iter().enumerate() {
            let left = (experts.len() - claimed) as u64 * expert;
            assert_eq!(held(&runtime), most.min(left), "limit {limit}");
            let slots = claim(&mut runtime, *group);
            assert!(slots.iter().flatten().all(Result::is_ok));
            assert!(slots.iter().any(Option::is_some), "limit {limit}");
        }
        assert!(runtime.payloads.prefetch.waiting.is_empty());
        assert_eq!(runtime.read_ahead_peak_bytes(), most);
    }
}

/// The queue is full of experts that nobody claims yet: one that waits is
/// needed now, comes back unread for its consumer to read, and is not queued
/// again behind it.
#[test]
fn a_group_needed_while_it_waits_never_waits_for_room() {
    let (_, _, expert) = tiny_layer(0);
    let (mut runtime, experts, _) = tiny_layer(expert);
    runtime.payloads.retain_prefetch(true);
    runtime.prefetch_group_payloads(&experts);
    for group in experts[1..].iter().rev() {
        assert!(claim(&mut runtime, *group).is_empty());
        assert_eq!(held(&runtime), expert);
    }
    assert!(runtime.payloads.prefetch.waiting.is_empty());
    assert!(!claim(&mut runtime, experts[0]).is_empty());
    assert_eq!(held(&runtime), 0);
}

/// Asking again does not queue twice, and ending the retention forgets what
/// still waits.
#[test]
fn waiting_groups_are_kept_once_and_forgotten_together() {
    let (_, _, expert) = tiny_layer(0);
    let (mut runtime, experts, _) = tiny_layer(expert);
    runtime.payloads.retain_prefetch(true);
    runtime.prefetch_group_payloads(&experts);
    runtime.prefetch_group_payloads(&experts);
    assert_eq!(runtime.payloads.prefetch.waiting.len(), experts.len() - 1);
    runtime.payloads.retain_prefetch(false);
    assert!(runtime.payloads.prefetch.waiting.is_empty());
    assert_eq!(held(&runtime), 0);
}

/// However high the limit, nothing is read ahead that the host store would
/// refuse: the rest keeps waiting.
#[test]
fn read_ahead_stops_at_what_the_host_store_could_admit() {
    let (_, _, expert) = tiny_layer(0);
    let (mut runtime, experts, _) = tiny_layer_in(5 * expert / 2, u64::MAX);
    runtime.payloads.retain_prefetch(true);
    runtime.prefetch_group_payloads(&experts);
    assert_eq!(held(&runtime), 2 * expert);
    assert_eq!(runtime.payloads.prefetch.waiting.len(), experts.len() - 2);
}

/// The pool has a bound of its own: an evicted expert is kept up to it, however
/// much is being read ahead, and what goes beyond it is dropped.
#[test]
fn evicted_buffers_are_kept_up_to_the_pool_cap_whatever_is_read_ahead() {
    let (_, _, expert) = tiny_layer(0);
    for limit in [0, expert, u64::MAX] {
        let (mut runtime, experts, _) = tiny_layer(limit);
        for group in &experts[..2] {
            require_ok(runtime.execute_scheduler_action(ensure_host(*group)));
        }
        runtime.payloads.retain_prefetch(true);
        runtime.prefetch_group_payloads(&experts[2..]);
        assert!(held(&runtime) > 0);
        let tensors = &runtime.weights.expected_groups[&experts[0]].tensors;
        let one: usize = tensors
            .iter()
            .filter_map(|tensor| PayloadBuffer::capacity_for(tensor.byte_len))
            .sum();
        runtime.payloads.pool = PayloadBufferPool::with_cap(one);
        for group in &experts[..2] {
            require_ok(runtime.evict_host_group(*group));
            assert_eq!(runtime.payload_pool_bytes(), one, "limit {limit}");
        }
    }
}

fn ensure_host(group: WeightGroupId) -> crate::SchedulerAction {
    crate::SchedulerAction::EnsureHost {
        group,
        operation_index: 0,
        execution: ExecutionContext::new(
            ExecutionTraceId::new(1),
            TokenId::new(0),
            TokenPosition::new(0),
        ),
    }
}

/// A prompt stopped after its first pass over a layer drops what that pass read
/// ahead and what still waits for room, and read-ahead is no longer kept.
#[test]
fn a_prompt_stopped_between_layers_leaves_no_read_ahead() {
    use crate::{GenerationControl, GenerationObserver, GenerationRequest, GenerationStep};

    struct StopAtOnce;
    impl GenerationObserver for StopAtOnce {
        fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
            GenerationControl::Continue
        }

        fn prompt_layer(&mut self) -> GenerationControl {
            GenerationControl::Stop
        }
    }

    let (_, _, expert) = tiny_layer(0);
    let (runtime, _, _) = tiny_layer(expert);
    let mut runtime = runtime.with_prompt_lanes(4);
    let prompt = (1..8).map(atlas_core::TokenId::new).collect();
    let request = GenerationRequest::from_prompt(atlas_core::ExecutionTraceId::new(48), prompt, 2);
    require_ok(runtime.generate_observed(request, &mut StopAtOnce));
    assert!(runtime.read_ahead_peak_bytes() > 0);
    assert!(runtime.payloads.prefetch.waiting.is_empty());
    assert_eq!(held(&runtime), 0);
    assert!(!runtime.payloads.prefetch.retain);
}

fn admit(runtime: &mut TinyRuntime) {
    let execution = ExecutionContext::new(
        ExecutionTraceId::new(1),
        TokenId::new(0),
        TokenPosition::new(0),
    );
    let mut measurements = crate::PreparationMeasurements::default();
    require_ok(runtime.admit_arrived_reads(0, execution, &mut measurements));
}

fn admitted(runtime: &TinyRuntime, experts: &[WeightGroupId]) -> Vec<bool> {
    let experts = experts.iter();
    experts
        .map(|&group| runtime.host_store().group(group).is_some())
        .collect()
}

/// Waits until every read queued so far has replied.
fn settle_reads(runtime: &mut TinyRuntime) {
    let started = Instant::now();
    while runtime.payloads.prefetch.arrived_groups().len()
        < runtime.payloads.prefetch.pending().count()
    {
        assert!(started.elapsed().as_secs() < 60, "a read never replied");
        std::thread::yield_now();
    }
}

const EVICTS: crate::WeightEvictionPolicy = crate::WeightEvictionPolicy::LeastRecentlyUsed;

/// Finished reads of kept experts go into the host store and make room for the
/// ones that wait; what no row needs stays where it is.
#[test]
fn finished_reads_of_kept_experts_move_into_the_host_store() {
    let (_, _, expert) = tiny_layer(0);
    let (runtime, experts, _) = tiny_layer(2 * expert);
    let mut runtime = runtime.with_weight_eviction(EVICTS);
    runtime.payloads.retain_prefetch(true);
    runtime.weights.keep_for_row([experts[0], experts[2]]);
    runtime.prefetch_group_payloads(&experts[..4]);
    let started = Instant::now();
    while !admitted(&runtime, &experts[2..3])[0] {
        assert!(
            started.elapsed().as_secs() < 60,
            "a finished read is not admitted"
        );
        admit(&mut runtime);
        std::thread::yield_now();
    }
    assert_eq!(
        admitted(&runtime, &experts[..4]),
        [true, false, true, false]
    );
    assert_eq!(held(&runtime), 2 * expert);
    assert!(runtime.payloads.prefetch.waiting.is_empty());
    assert_eq!(runtime.read_ahead_peak_bytes(), 2 * expert);
}

/// Replies come through a channel the test holds, so nothing depends on time.
#[test]
fn a_missing_or_failed_read_is_left_for_the_load_that_needs_it() {
    let (_dir, index) = fixture();
    let (runtime, experts, _) = tiny_layer(u64::MAX);
    let mut runtime = runtime.with_weight_eviction(EVICTS);
    runtime.payloads.retain_prefetch(true);
    runtime.weights.keep_for_row(experts[..3].iter().copied());
    let (sender, results) = std::sync::mpsc::channel();
    let selected = vec![(experts[0], 2), (experts[1], 1), (experts[2], 1)];
    runtime.payloads.prefetch.in_flight = Some(InFlight::new(results, selected, 4));
    let failed = || {
        Err(atlas_checkpoint::CheckpointError::MissingWeightMap {
            path: "gone".into(),
        })
    };
    // One of two reads of the first group, a failure and the lost half of a pair.
    require_ok(sender.send((0, Some(read_of(&index)))));
    require_ok(sender.send((2, Some(failed()))));
    require_ok(sender.send((3, None)));
    assert!(runtime.payloads.prefetch.arrived_groups().is_empty());
    admit(&mut runtime);
    assert_eq!(admitted(&runtime, &experts[..3]), [false; 3]);
    require_ok(sender.send((1, Some(read_of(&index)))));
    assert_eq!(runtime.payloads.prefetch.arrived_groups(), [experts[0]]);
    drop(sender);
    let slots = claim(&mut runtime, experts[1]);
    assert!(matches!(slots.front(), Some(Some(Err(_)))));
}

/// An early load never drives out what a row still needs.
#[test]
fn finished_reads_wait_where_only_kept_experts_could_make_room() {
    let (_, _, expert) = tiny_layer(0);
    let (runtime, experts, _) = tiny_layer_in(4 * expert, u64::MAX);
    let mut runtime = runtime.with_weight_eviction(EVICTS);
    for group in &experts[..4] {
        require_ok(runtime.execute_scheduler_action(ensure_host(*group)));
    }
    runtime.payloads.retain_prefetch(true);
    runtime.weights.keep_for_row([experts[0], experts[4]]);
    runtime.prefetch_group_payloads(&experts[4..5]);
    settle_reads(&mut runtime);
    runtime
        .weights
        .protect_weight_groups(experts[1..4].iter().copied());
    admit(&mut runtime);
    assert_eq!(
        admitted(&runtime, &experts[..5]),
        [true, true, true, true, false]
    );
    runtime.weights.clear_weight_protection();
    admit(&mut runtime);
    assert_eq!(
        admitted(&runtime, &experts[..5]),
        [true, false, true, true, true]
    );
}

/// What waits for one layer is read in the order of its experts, behind what
/// waits for an earlier layer; what is queued already stays queued.
#[test]
fn waiting_reads_of_a_layer_stand_in_the_order_of_its_experts() {
    let (_, _, expert) = tiny_layer(0);
    let (mut runtime, experts, _) = tiny_layer(expert);
    let mut layers = Vec::new();
    for (index, operation) in runtime.plan.operations().iter().enumerate() {
        if let Some(routed) = operation.routed_weight_groups() {
            layers.push((index, routed.candidates().collect::<Vec<_>>()));
        }
    }
    let [(_, first), (operation, second)] = [layers[0].clone(), layers[1].clone()];
    assert_eq!(first, experts);
    runtime.payloads.retain_prefetch(true);
    let before = runtime.weights.decision_clock();
    // One group is queued, the others wait: two of the first layer, three of the second.
    let asked = [
        first[4], first[3], first[1], second[4], second[0], second[2],
    ];
    runtime.prefetch_group_payloads(&asked);
    runtime.order_waiting_reads(operation);
    let waiting: Vec<_> = runtime.payloads.prefetch.waiting.iter().copied().collect();
    assert_eq!(
        waiting,
        [first[3], first[1], second[0], second[2], second[4]]
    );
    let pending: Vec<_> = runtime.payloads.prefetch.pending().collect();
    assert_eq!(pending, [first[4]]);
    // An operation without experts changes nothing.
    runtime.order_waiting_reads(0);
    assert_eq!(runtime.payloads.prefetch.waiting, waiting);
    assert_eq!(runtime.weights.decision_clock(), before);
}
