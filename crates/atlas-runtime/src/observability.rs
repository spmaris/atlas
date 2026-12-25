use crate::RuntimeError;
use atlas_backend::DeviceId;
use atlas_core::{ExecutionContext, ExpertSelection};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightSource {
    DeviceResidentHit,
    HostResidentHit,
    StorageLoad,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WeightMovement {
    DeviceOnly,
    HostToDevice,
    StorageToHostToDevice,
}
impl WeightSource {
    #[must_use]
    pub const fn movement(self) -> WeightMovement {
        match self {
            Self::DeviceResidentHit => WeightMovement::DeviceOnly,
            Self::HostResidentHit => WeightMovement::HostToDevice,
            Self::StorageLoad => WeightMovement::StorageToHostToDevice,
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PreparationMeasurements {
    pub measurement_saturated: bool,
    pub checkpoint_bytes_attempted: u64,
    pub checkpoint_bytes: u64,
    pub h2d_bytes_attempted: u64,
    pub h2d_bytes: u64,
    pub h2d_bytes_uncertain: u64,
    pub device_evictions: u64,
    pub host_evictions: u64,
    pub synchronization_nanoseconds: u128,
    pub preparation_nanoseconds: u128,
    /// Thread time allocating and zero-filling host payload buffers, summed over
    /// every tensor including those read on reader threads (may exceed wall time).
    pub payload_allocation_nanoseconds: u128,
    /// Thread time in positioned checkpoint reads, summed like
    /// `payload_allocation_nanoseconds` (may exceed wall time).
    pub payload_read_nanoseconds: u128,
    /// Wall time the token thread spent obtaining payload bytes: the concurrent
    /// prefetch call plus any serial checkpoint read.
    pub payload_wait_nanoseconds: u128,
    pub device_allocation_nanoseconds: u128,
    pub h2d_copy_nanoseconds: u128,
    pub eviction_nanoseconds: u128,
}
#[derive(Debug, Default)]
pub(crate) struct ExecutionMeasurements {
    pub execution_nanoseconds: u128,
    pub synchronization_nanoseconds: u128,
    pub measurement_saturated: bool,
    /// The operation's per-launch waits are skipped: a token window covers them.
    pub defer: bool,
}
impl ExecutionMeasurements {
    pub(crate) fn accumulate(
        &self,
        execution: &mut u128,
        synchronization: &mut u128,
        saturated: &mut bool,
    ) {
        *saturated |= self.measurement_saturated;
        add_time(execution, self.execution_nanoseconds, saturated);
        add_time(synchronization, self.synchronization_nanoseconds, saturated);
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResolutionResult {
    Ready,
    CapacityRefused,
    Failed,
    NotAttempted,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RoutingMeasurements {
    pub measurement_saturated: bool,
    pub score_cleanup_attempted: bool,
    pub preparation: PreparationMeasurements,
    pub execution_nanoseconds: u128,
    pub synchronization_nanoseconds: u128,
    pub score_readback_bytes_attempted: u64,
    pub score_readback_bytes: u64,
    pub score_readback_nanoseconds: u128,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CleanupStatus {
    #[default]
    NotNeeded,
    Released,
    Failed,
    Quarantined,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ExpertMeasurements {
    pub allocated_outputs: u64,
    pub execution_nanoseconds: u128,
    pub synchronization_nanoseconds: u128,
    pub barrier_nanoseconds: u128,
    pub measurement_saturated: bool,
    pub executed_experts: u64,
    pub quarantined_bytes: u64,
    pub cleanup: CleanupStatus,
}
#[derive(Clone, Debug, PartialEq)]
pub struct WeightResolution {
    pub execution: ExecutionContext,
    pub operation_index: usize,
    pub layer: u32,
    pub selection: ExpertSelection,
    pub initial_source: WeightSource,
    pub movement: WeightMovement,
    pub measurements: PreparationMeasurements,
    pub host_bytes_retained: u64,
    pub device_ready: bool,
    pub device: DeviceId,
    pub result: ResolutionResult,
    pub cleanup: CleanupStatus,
    pub quarantined_bytes: u64,
}
#[must_use = "inspect the typed preparation result and its measurements"]
#[derive(Debug)]
pub struct WeightResolutionOutcome {
    pub observation: WeightResolution,
    pub result: Result<(), RuntimeError>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenSummary {
    pub execution: ExecutionContext,
    pub expert_execution_attempted: bool,
    pub executed_expert_count: u64,
    pub selected_expert_count: u64,
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub storage_hits: u64,
    pub checkpoint_bytes: u64,
    pub checkpoint_bytes_attempted: u64,
    pub h2d_bytes: u64,
    pub h2d_bytes_attempted: u64,
    pub h2d_bytes_uncertain: u64,
    pub device_evictions: u64,
    pub host_evictions: u64,
    pub preparation_nanoseconds: u128,
    pub payload_allocation_nanoseconds: u128,
    pub payload_read_nanoseconds: u128,
    pub payload_wait_nanoseconds: u128,
    pub device_allocation_nanoseconds: u128,
    pub h2d_copy_nanoseconds: u128,
    pub eviction_nanoseconds: u128,
    pub execution_nanoseconds: u128,
    pub synchronization_nanoseconds: u128,
    pub barrier_nanoseconds: u128,
    pub score_readback_bytes: u64,
    pub score_readback_bytes_attempted: u64,
    pub score_readback_nanoseconds: u128,
    pub logits_readback_bytes_attempted: u64,
    /// Bytes confirmed only after logits readback synchronization succeeds.
    pub logits_readback_bytes: u64,
    pub logits_readback_bytes_uncertain: u64,
    pub logits_readback_nanoseconds: u128,
    pub quarantined_bytes: u64,
    pub cleanup: CleanupStatus,
    pub failed: bool,
    pub measurement_saturated: bool,
}
#[must_use = "finish the token explicitly to emit its single summary"]
pub struct TokenExecution {
    pub(crate) summary: TokenSummary,
    /// The selected logit and, when `digest`, the FNV digest of the logits.
    pub(crate) logits: Option<(f32, Option<u64>)>,
    pub(crate) choice: crate::TokenChoice,
    /// Whether the host digests the logits it reads back.
    pub(crate) digest: bool,
    /// The compressed rows this position's layers chose so far.
    pub(crate) selections: crate::PositionSelections,
}
impl TokenExecution {
    pub fn new(execution: ExecutionContext) -> Self {
        Self {
            summary: TokenSummary {
                execution,
                expert_execution_attempted: false,
                executed_expert_count: 0,
                selected_expert_count: 0,
                vram_hits: 0,
                ram_hits: 0,
                storage_hits: 0,
                checkpoint_bytes: 0,
                checkpoint_bytes_attempted: 0,
                h2d_bytes: 0,
                h2d_bytes_attempted: 0,
                h2d_bytes_uncertain: 0,
                device_evictions: 0,
                host_evictions: 0,
                preparation_nanoseconds: 0,
                payload_allocation_nanoseconds: 0,
                payload_read_nanoseconds: 0,
                payload_wait_nanoseconds: 0,
                device_allocation_nanoseconds: 0,
                h2d_copy_nanoseconds: 0,
                eviction_nanoseconds: 0,
                execution_nanoseconds: 0,
                synchronization_nanoseconds: 0,
                barrier_nanoseconds: 0,
                score_readback_bytes: 0,
                score_readback_bytes_attempted: 0,
                score_readback_nanoseconds: 0,
                logits_readback_bytes_attempted: 0,
                logits_readback_bytes: 0,
                logits_readback_bytes_uncertain: 0,
                logits_readback_nanoseconds: 0,
                quarantined_bytes: 0,
                cleanup: CleanupStatus::NotNeeded,
                failed: false,
                measurement_saturated: false,
            },
            logits: None,
            choice: crate::TokenChoice::Greedy,
            digest: true,
            selections: crate::PositionSelections::default(),
        }
    }
    #[must_use]
    pub fn finish(self) -> TokenSummary {
        let s = self.summary;
        tracing::info!(execution_trace_id=s.execution.execution_trace_id().value(),token_id=s.execution.token_id().value(),token_position=s.execution.token_position().value(),selected_expert_count=s.selected_expert_count,vram_hit_count=s.vram_hits,ram_hit_count=s.ram_hits,storage_hit_count=s.storage_hits,checkpoint_bytes=s.checkpoint_bytes,checkpoint_bytes_attempted=s.checkpoint_bytes_attempted,h2d_bytes=s.h2d_bytes,h2d_bytes_attempted=s.h2d_bytes_attempted,h2d_bytes_uncertain=s.h2d_bytes_uncertain,device_evictions=s.device_evictions,host_evictions=s.host_evictions,preparation_nanoseconds=s.preparation_nanoseconds,payload_allocation_nanoseconds=s.payload_allocation_nanoseconds,payload_read_nanoseconds=s.payload_read_nanoseconds,payload_wait_nanoseconds=s.payload_wait_nanoseconds,device_allocation_nanoseconds=s.device_allocation_nanoseconds,h2d_copy_nanoseconds=s.h2d_copy_nanoseconds,eviction_nanoseconds=s.eviction_nanoseconds,execution_nanoseconds=s.execution_nanoseconds,synchronization_nanoseconds=s.synchronization_nanoseconds,barrier_nanoseconds=s.barrier_nanoseconds,score_readback_bytes=s.score_readback_bytes,score_readback_bytes_attempted=s.score_readback_bytes_attempted,score_readback_nanoseconds=s.score_readback_nanoseconds,logits_readback_bytes_attempted=s.logits_readback_bytes_attempted,logits_readback_bytes=s.logits_readback_bytes,logits_readback_bytes_uncertain=s.logits_readback_bytes_uncertain,logits_readback_nanoseconds=s.logits_readback_nanoseconds,quarantined_bytes=s.quarantined_bytes,cleanup=?s.cleanup,failed=s.failed,measurement_saturated=s.measurement_saturated,executed_expert_count=s.executed_expert_count,expert_execution_attempted=s.expert_execution_attempted,scope=if s.expert_execution_attempted{"routing_and_selected_experts"}else{"routing_and_preparation"},expert_execution=s.executed_expert_count>0,"token routing summary");
        s
    }
    pub(crate) fn record_preparation(&mut self, m: PreparationMeasurements) {
        let s = &mut self.summary;
        s.measurement_saturated |= m.measurement_saturated;
        add(
            &mut s.checkpoint_bytes,
            m.checkpoint_bytes,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.checkpoint_bytes_attempted,
            m.checkpoint_bytes_attempted,
            &mut s.measurement_saturated,
        );
        add(&mut s.h2d_bytes, m.h2d_bytes, &mut s.measurement_saturated);
        add(
            &mut s.h2d_bytes_attempted,
            m.h2d_bytes_attempted,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.h2d_bytes_uncertain,
            m.h2d_bytes_uncertain,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.device_evictions,
            m.device_evictions,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.host_evictions,
            m.host_evictions,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.preparation_nanoseconds,
            m.preparation_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.synchronization_nanoseconds,
            m.synchronization_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.payload_allocation_nanoseconds,
            m.payload_allocation_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.payload_read_nanoseconds,
            m.payload_read_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.payload_wait_nanoseconds,
            m.payload_wait_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.device_allocation_nanoseconds,
            m.device_allocation_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.h2d_copy_nanoseconds,
            m.h2d_copy_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.eviction_nanoseconds,
            m.eviction_nanoseconds,
            &mut s.measurement_saturated,
        );
    }
    pub(crate) fn record_execution(&mut self, m: ExecutionMeasurements) {
        m.accumulate(
            &mut self.summary.execution_nanoseconds,
            &mut self.summary.synchronization_nanoseconds,
            &mut self.summary.measurement_saturated,
        );
    }
    pub(crate) fn record_router(&mut self, m: RoutingMeasurements) {
        self.record_preparation(m.preparation);
        let s = &mut self.summary;
        s.measurement_saturated |= m.measurement_saturated;
        add_time(
            &mut s.execution_nanoseconds,
            m.execution_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.synchronization_nanoseconds,
            m.synchronization_nanoseconds,
            &mut s.measurement_saturated,
        );
        add_time(
            &mut s.score_readback_nanoseconds,
            m.score_readback_nanoseconds,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.score_readback_bytes,
            m.score_readback_bytes,
            &mut s.measurement_saturated,
        );
        add(
            &mut s.score_readback_bytes_attempted,
            m.score_readback_bytes_attempted,
            &mut s.measurement_saturated,
        );
    }
    pub(crate) fn selected(&mut self, source: WeightSource) {
        let s = &mut self.summary;
        add(
            &mut s.selected_expert_count,
            1,
            &mut s.measurement_saturated,
        );
        self.hit(source);
    }
    pub(crate) fn hit(&mut self, source: WeightSource) {
        let s = &mut self.summary;
        let count = match source {
            WeightSource::DeviceResidentHit => &mut s.vram_hits,
            WeightSource::HostResidentHit => &mut s.ram_hits,
            WeightSource::StorageLoad => &mut s.storage_hits,
        };
        add(count, 1, &mut s.measurement_saturated);
    }
    pub(crate) fn cleanup(&mut self, status: CleanupStatus) {
        let rank = |s| match s {
            CleanupStatus::NotNeeded => 0,
            CleanupStatus::Released => 1,
            CleanupStatus::Failed => 2,
            CleanupStatus::Quarantined => 3,
        };
        if rank(status) > rank(self.summary.cleanup) {
            self.summary.cleanup = status;
        }
    }
    pub(crate) fn quarantine(&mut self, bytes: u64) {
        add(
            &mut self.summary.quarantined_bytes,
            bytes,
            &mut self.summary.measurement_saturated,
        );
        if bytes != 0 {
            self.cleanup(CleanupStatus::Quarantined);
        }
    }
}
pub(crate) fn add(value: &mut u64, amount: u64, saturated: &mut bool) {
    *value = match value.checked_add(amount) {
        Some(v) => v,
        None => {
            *saturated = true;
            u64::MAX
        }
    };
}
pub(crate) fn add_time(value: &mut u128, amount: u128, saturated: &mut bool) {
    *value = match value.checked_add(amount) {
        Some(v) => v,
        None => {
            *saturated = true;
            u128::MAX
        }
    };
}
pub(crate) fn add_elapsed(value: &mut u128, started: std::time::Instant, saturated: &mut bool) {
    add_time(value, started.elapsed().as_nanos(), saturated);
}
pub(crate) fn emit_resolution(routing_operation_index: usize, r: &WeightResolution) {
    let e = r.execution;
    let selected = r.selection;
    tracing::info!(execution_trace_id=e.execution_trace_id().value(),token_id=e.token_id().value(),token_position=e.token_position().value(),operation_index=r.operation_index,routing_operation_index,layer=r.layer,group_id=selected.group().value(),selection_rank=selected.rank(),raw_router_score=f64::from(selected.raw_score()),normalized_routing_weight=selected.normalized_weight().map(f64::from),initial_source=?r.initial_source,movement_path=?r.movement,cache_result=if r.initial_source==WeightSource::StorageLoad{"miss"}else{"hit"},checkpoint_bytes_attempted=r.measurements.checkpoint_bytes_attempted,checkpoint_bytes=r.measurements.checkpoint_bytes,host_bytes_retained=r.host_bytes_retained,h2d_bytes_attempted=r.measurements.h2d_bytes_attempted,h2d_bytes=r.measurements.h2d_bytes,h2d_bytes_uncertain=r.measurements.h2d_bytes_uncertain,backend_kind=r.device.backend().name(),device_ordinal=r.device.ordinal(),device_ready=r.device_ready,preparation_nanoseconds=r.measurements.preparation_nanoseconds,payload_allocation_nanoseconds=r.measurements.payload_allocation_nanoseconds,payload_read_nanoseconds=r.measurements.payload_read_nanoseconds,payload_wait_nanoseconds=r.measurements.payload_wait_nanoseconds,device_allocation_nanoseconds=r.measurements.device_allocation_nanoseconds,h2d_copy_nanoseconds=r.measurements.h2d_copy_nanoseconds,eviction_nanoseconds=r.measurements.eviction_nanoseconds,synchronization_nanoseconds=r.measurements.synchronization_nanoseconds,execution_nanoseconds=0_u64,quarantined_bytes=r.quarantined_bytes,cleanup=?r.cleanup,result=?r.result,movement_completed=r.result==ResolutionResult::Ready,eviction="not_requested",expert_execution=false,"selected weight resolution");
}
