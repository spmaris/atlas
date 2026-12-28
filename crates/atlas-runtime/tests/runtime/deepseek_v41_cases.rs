//! DeepSeek-V4.1 layers on any backend, each fed with the inputs the reference
//! had. With the quantisers on, one value rounded the other way changes later
//! choices, so whole runs only agree where every sum is exact.

use std::collections::BTreeMap;

use atlas_backend::{BackendError, ModelBackend};
use atlas_checkpoint::CheckpointIndex;
use atlas_core::{
    ActivationId, DynamicBlockFp8Ue8m0Policy, ExecutionContext, ExecutionTraceId, KvCacheId,
    KvQuantizationSpan, ModelPlan, Operation, OperationKind, OutputRounding, QuantizedInputPolicy,
    StoredDType, TokenId, TokenPosition, WeightGroup, WeightGroupId, WeightGroupKind,
};
use atlas_oracle::config::NumericsMode;
use atlas_oracle::deepseek_v41::{DeepSeekV41Model, PositionTrace};
use atlas_runtime::{
    ActivationStoreCapacity, DeviceStoreCapacity, FailureKind, GenerationControl,
    GenerationObserver, GenerationRequest, GenerationStep, GenerationStopReason, HostStoreCapacity,
    KvCacheGeometry, KvCacheRole, KvCacheStoreCapacity, OperationInput, PositionSelections,
    ResidencyTier, Runtime, RuntimeDeviceCapacity, RuntimeError, SchedulerAction,
    SchedulerActionOutcome, SharedRowCaches, TierFailure, TierState, TokenExecution, logits_digest,
};
use atlas_testkit::{
    deepseek_v41_engine_fixture::EngineTiny, deepseek_v41_tiny_fixture::TINY_TOKENS,
    latent_fixture::f32_values, ok,
};
use serde_json::Value;

/// Reads bytes of a device allocation.
pub type Read<B> = fn(
    &B,
    &<B as atlas_backend::DeviceMemoryBackend>::Allocation,
    u64,
    u64,
) -> Result<Vec<u8>, BackendError>;

pub struct Device<B: ModelBackend> {
    pub open: fn() -> B,
    pub read: Read<B>,
}

/// One compared output: what it is, the engine's values, the reference's.
pub struct Compared {
    pub label: String,
    pub engine: Vec<f32>,
    pub reference: Vec<f32>,
}

impl Compared {
    pub fn mismatches(&self) -> usize {
        assert_eq!(self.engine.len(), self.reference.len(), "{}", self.label);
        self.engine
            .iter()
            .zip(&self.reference)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    }

    /// Norm of the difference over the norm of the reference.
    pub fn relative_error(&self) -> f64 {
        let norm =
            |values: &mut dyn Iterator<Item = f64>| values.map(|v| v * v).sum::<f64>().sqrt();
        let pairs = self.engine.iter().zip(&self.reference);
        let error = norm(&mut pairs.map(|(a, b)| f64::from(*a) - f64::from(*b)));
        error / norm(&mut self.reference.iter().map(|value| f64::from(*value)))
    }
}

pub fn assert_bit_equal(compared: &[Compared]) {
    assert!(!compared.is_empty());
    for one in compared {
        assert_eq!(one.mismatches(), 0, "{}", one.label);
        assert!(one.reference.iter().any(|value| *value != 0.0));
    }
}

/// Prints how far the engine is off and bounds the worst output.
pub fn assert_close(name: &str, compared: &[Compared], limit: f64) {
    assert!(!compared.is_empty());
    let mismatches: usize = compared.iter().map(Compared::mismatches).sum();
    let values: usize = compared.iter().map(|one| one.engine.len()).sum();
    let mut worst = (0.0, "");
    for one in compared {
        let error = one.relative_error();
        assert!(error.is_finite(), "{}", one.label);
        if error > worst.0 {
            worst = (error, one.label.as_str());
        }
    }
    println!(
        "{name}: {mismatches} of {values} values differ, worst relative error {:.2e} ({})",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= limit,
        "{name}: {} is off by {:e}",
        worst.1,
        worst.0
    );
}

pub fn runtime<B: ModelBackend>(tiny: &EngineTiny, plan: ModelPlan, memory: B) -> Runtime<B> {
    runtime_of(tiny.index(), plan, tiny.token_classes(), memory)
}

pub fn runtime_of<B: ModelBackend>(
    index: CheckpointIndex,
    plan: ModelPlan,
    classes: Vec<u32>,
    memory: B,
) -> Runtime<B> {
    let capacity = ok(ok(RuntimeDeviceCapacity::new(
        DeviceStoreCapacity::new(1 << 26),
        ActivationStoreCapacity::new(1 << 22),
    ))
    .with_kv_caches(KvCacheStoreCapacity::new(1 << 22)));
    let runtime = ok(Runtime::new(
        plan,
        index,
        HostStoreCapacity::new(1 << 26),
        capacity,
        memory,
    ));
    ok(runtime.with_token_classes(classes))
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Site {
    Attention,
    Experts,
}

/// The engine with an embedding table that holds the reference's sublayer
/// inputs, and a plan of nothing but the sublayers.
pub struct Fed<B: ModelBackend> {
    pub runtime: Runtime<B>,
    read: Read<B>,
    tokens: BTreeMap<(Site, usize, usize), u64>,
    pub positions: Vec<PositionTrace>,
}

impl<B: ModelBackend> Fed<B> {
    /// `config` with quantisers on, over all of `TINY_TOKENS`. `keep` picks the
    /// attention layers of the plan.
    pub fn new(config: &Value, device: &Device<B>, keep: impl Fn(u32) -> bool) -> Self {
        Self::with_policy(config, device, keep, |policy| policy)
    }

    /// [`Self::new`] with an edited policy; the reference keeps its own.
    pub fn with_policy(
        config: &Value,
        device: &Device<B>,
        keep: impl Fn(u32) -> bool,
        edit: impl Fn(QuantizedInputPolicy) -> QuantizedInputPolicy,
    ) -> Self {
        let mode = NumericsMode::UpstreamQat;
        let reference = EngineTiny::new(config.clone()).oracle_run(mode);
        let mut tokens = BTreeMap::new();
        let mut rows = Vec::new();
        for (position, trace) in reference.iter().enumerate() {
            for (layer, trace) in trace.layers.iter().enumerate() {
                for (site, input) in [
                    (Site::Attention, &trace.attention_input),
                    (Site::Experts, &trace.moe_input),
                ] {
                    tokens.insert((site, layer, position), rows.len() as u64);
                    rows.push(input.clone());
                }
            }
        }
        let tiny = EngineTiny::with_embeddings(config.clone(), &rows);
        let plan = sublayers(&tiny.plan(mode), keep);
        let policy = edit(plan.quantized_input_policy());
        let plan = plan.with_quantized_input_policy(policy);
        Self {
            runtime: runtime(&tiny, plan, (device.open)()),
            read: device.read,
            tokens,
            positions: reference,
        }
    }

    pub fn operation(&self, wanted: impl Fn(&OperationKind) -> bool) -> usize {
        let operations = self.runtime.plan().operations();
        match operations.iter().position(|one| wanted(one.kind())) {
            Some(index) => index,
            None => panic!("the plan lacks the operation"),
        }
    }

    fn context(&self, site: Site, layer: usize, position: usize) -> ExecutionContext {
        ExecutionContext::new(
            ExecutionTraceId::new(41),
            TokenId::new(self.tokens[&(site, layer, position)]),
            TokenPosition::new(position as u64),
        )
    }

    fn input(&mut self, execution: ExecutionContext) -> ActivationId {
        let input = OperationInput::Token { execution };
        let mut output = None;
        for action in ok(self.runtime.next_actions(0, Some(input), None)) {
            if let SchedulerActionOutcome::Executed { activation, .. } =
                ok(self.runtime.execute_embedding_scheduler_action(action))
            {
                output = Some(activation);
            }
        }
        match output {
            Some(activation) => activation,
            None => panic!("the embedding published nothing"),
        }
    }

    pub fn take(&mut self, id: ActivationId) -> Vec<f32> {
        let Some(activation) = self.runtime.activation_store().activation(id) else {
            panic!("activation {id:?} is not resident");
        };
        let span = activation.span();
        let allocation = activation.allocations()[span.allocation_index()].allocation();
        let memory = self.runtime.device_memory();
        let bytes = ok((self.read)(
            memory,
            allocation,
            span.offset(),
            span.length(),
        ));
        ok(self.runtime.evict_activation(id));
        f32_values(&bytes)
    }

    /// Runs the window-only attention of `layer` at every position in turn.
    pub fn window_attention(&mut self, layer: usize) -> Vec<Compared> {
        let kind = OperationKind::Attention {
            layer: layer as u32,
        };
        let operation = self.operation(|one| *one == kind);
        let window = self.window_cache(layer);
        (0..self.positions.len())
            .map(|position| {
                let execution = self.context(Site::Attention, layer, position);
                let activation = self.input(execution);
                let input = OperationInput::ActivationWithKvCache {
                    execution,
                    activation,
                    kv_cache: window,
                };
                let mut output = None;
                for action in ok(self.runtime.next_actions(operation, Some(input), None)) {
                    output = match ok(self.runtime.execute_attention_scheduler_action(action)) {
                        SchedulerActionOutcome::Executed { activation, .. } => Some(activation),
                        _ => None,
                    };
                }
                ok(self.runtime.evict_activation(activation));
                let Some(output) = output else {
                    panic!("the attention published nothing");
                };
                Compared {
                    label: format!("layer {layer} attention at {position}"),
                    engine: self.take(output),
                    reference: self.positions[position].layers[layer]
                        .attention
                        .output
                        .clone(),
                }
            })
            .collect()
    }

    pub fn window_cache(&mut self, layer: usize) -> KvCacheId {
        let kind = OperationKind::Attention {
            layer: layer as u32,
        };
        let operation = self.operation(|one| *one == kind);
        let head_dimension = match self.runtime.plan().operations()[operation].attention() {
            Some(atlas_core::AttentionPlan::LatentSink(plan)) => plan.head_dimension(),
            _ => panic!("not a latent attention"),
        };
        ok(self.runtime.create_kv_cache(KvCacheGeometry::new(
            layer as u32,
            KvCacheRole::KeyValue,
            self.positions.len() as u64,
            1,
            head_dimension,
            StoredDType::F32,
        )))
    }

    /// Routes and runs the experts of `layer` at every position.
    pub fn experts(&mut self, layer: usize) -> Vec<Compared> {
        let kind = OperationKind::Routing {
            layer: layer as u32,
        };
        let router = self.operation(|one| *one == kind);
        let mut compared = Vec::new();
        for position in 0..self.positions.len() {
            let execution = self.context(Site::Experts, layer, position);
            let activation = self.input(execution);
            let mut token = TokenExecution::new(execution);
            self.prepare_router(router, execution, activation);
            let (decision, outcome) =
                ok(token.route_and_execute(&mut self.runtime, router, router + 1, activation));
            ok(self.runtime.evict_activation(activation));
            let SchedulerActionOutcome::Executed { activation, .. } = outcome else {
                panic!("the experts published nothing");
            };
            let expected = self.positions[position].layers[layer].moe.clone();
            let (mut ids, mut weights) = (Vec::new(), Vec::new());
            for selection in decision.selections() {
                let group = self.runtime.plan().weight_group(selection.group());
                match group.map(WeightGroup::kind) {
                    Some(WeightGroupKind::Expert { expert, .. }) => ids.push(*expert as usize),
                    other => panic!("selected {other:?}"),
                }
                weights.extend(selection.normalized_weight());
            }
            assert_eq!(ids, expected.expert_ids, "layer {layer} at {position}");
            compared.push(Compared {
                label: format!("layer {layer} expert weights at {position}"),
                engine: weights,
                reference: expected.expert_weights,
            });
            compared.push(Compared {
                label: format!("layer {layer} experts at {position}"),
                engine: self.take(activation),
                reference: expected.output,
            });
        }
        compared
    }

    fn prepare_router(&mut self, router: usize, execution: ExecutionContext, input: ActivationId) {
        let input = OperationInput::Activation {
            execution,
            activation: input,
        };
        for action in ok(self.runtime.next_actions(router, Some(input), None)) {
            if !matches!(action, SchedulerAction::Execute { .. }) {
                ok(self.runtime.execute_scheduler_action(action));
            }
        }
    }
}

/// The embedding, the attention of the layers `keep` picks, and all experts.
fn sublayers(plan: &ModelPlan, keep: impl Fn(u32) -> bool) -> ModelPlan {
    let operations: Vec<Operation> = plan
        .operations()
        .iter()
        .filter(|operation| match operation.kind() {
            OperationKind::Embedding
            | OperationKind::Routing { .. }
            | OperationKind::SparseExperts { .. } => true,
            OperationKind::Attention { layer } => keep(*layer),
            _ => false,
        })
        .cloned()
        .collect();
    ok(ModelPlan::new(
        "sublayers",
        plan.tensors().cloned().collect(),
        plan.weight_groups().cloned().collect(),
        operations,
    ))
    .with_quantized_input_policy(plan.quantized_input_policy())
}

trait OracleRun {
    fn oracle_run(&self, mode: NumericsMode) -> Vec<PositionTrace>;
}

impl OracleRun for EngineTiny {
    /// All of `TINY_TOKENS` as one chunk.
    fn oracle_run(&self, mode: NumericsMode) -> Vec<PositionTrace> {
        let model = self.oracle(mode);
        ok(model.forward(&mut model.new_state(), &TINY_TOKENS))
    }
}

/// Window-only layers 0 and 1, then the experts of every layer.
pub fn window_and_experts<B: ModelBackend>(config: &Value, device: &Device<B>) -> Vec<Compared> {
    let mut fed = Fed::new(config, device, |layer| layer < 2);
    let mut compared = Vec::new();
    for layer in 0..2 {
        compared.extend(fed.window_attention(layer));
    }
    for layer in 0..10 {
        compared.extend(fed.experts(layer));
    }
    compared
}

/// The window attention under each policy that lacks one part of the
/// reference's numerics must differ from the reference. (The group width shows
/// only where values underflow, so the backend tests cover it.)
pub fn every_policy_part_shows<B: ModelBackend>(config: &Value, device: &Device<B>) {
    let policy = |kv_block, span, output_down: bool| {
        let policy = ok(DynamicBlockFp8Ue8m0Policy::new(
            32,
            kv_block,
            OutputRounding::Bf16,
        ))
        .with_kv_span(span);
        QuantizedInputPolicy::DynamicBlockFp8Ue8m0(if output_down {
            policy.with_quantized_output_down_input()
        } else {
            policy
        })
    };
    let mismatches = |policy| {
        let mut fed = Fed::with_policy(config, device, |layer| layer == 0, |_| policy);
        let compared = fed.window_attention(0);
        compared.iter().map(Compared::mismatches).sum::<usize>()
    };
    let whole = KvQuantizationSpan::WholeRow;
    assert_eq!(mismatches(policy(32, whole, true)), 0);
    for (name, broken) in [
        (
            "rotary tail left out",
            policy(16, KvQuantizationSpan::NonRotary, true),
        ),
        ("plain output-down input", policy(32, whole, false)),
        ("no quantisers", QuantizedInputPolicy::NoneF32),
    ] {
        assert!(mismatches(broken) > 0, "{name} changes nothing");
    }
}

/// The logits step at one position: the engine's choice against the
/// reference's full row, for the same tokens before it.
pub struct Step {
    pub position: usize,
    pub token: u64,
    pub logit: f32,
    pub digest: Option<u64>,
    pub reference: Vec<f32>,
}

impl Step {
    fn best(&self) -> usize {
        let mut best = 0;
        for (index, logit) in self.reference.iter().enumerate() {
            if *logit > self.reference[best] {
                best = index;
            }
        }
        best
    }

    pub fn is_exact(&self) -> bool {
        self.token == self.best() as u64
            && self.logit.to_bits() == self.reference[self.best()].to_bits()
            && self.digest == Some(logits_digest(&self.reference))
    }
}

/// Generates `count` tokens after the first `prompt` of `TINY_TOKENS`, then has
/// the reference evaluate the same tokens one by one after the prompt.
pub fn generated<B: ModelBackend>(
    runtime: &mut Runtime<B>,
    reference: &DeepSeekV41Model,
    prompt: usize,
    count: usize,
) -> Vec<Step> {
    let tokens = TINY_TOKENS[..prompt]
        .iter()
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let request = GenerationRequest::from_prompt(ExecutionTraceId::new(42), tokens, count as u64);
    let outcome = ok(runtime.generate(request.with_logits_digests(true)));
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    let mut state = reference.new_state();
    let mut positions = ok(reference.forward(&mut state, &TINY_TOKENS[..prompt]));
    for token in &outcome.tokens()[..count - 1] {
        positions.extend(ok(reference.forward(&mut state, &[token.value() as u32])));
    }
    outcome
        .steps()
        .iter()
        .zip(positions.split_off(prompt - 1))
        .map(|(step, trace)| Step {
            position: step.position().value() as usize,
            token: step.selected_token().value(),
            logit: step.selected_logit(),
            digest: step.logits_digest(),
            reference: trace.logits,
        })
        .collect()
}

pub fn assert_exact_steps(steps: &[Step]) {
    for step in steps {
        assert!(step.is_exact(), "position {}", step.position);
    }
    let tokens: std::collections::BTreeSet<u64> = steps.iter().map(|step| step.token).collect();
    assert!(tokens.len() > 1, "every position selects {tokens:?}");
}

/// Bounds the error of the chosen logit by a share of the largest one.
pub fn assert_near_steps(name: &str, steps: &[Step], limit: f32) {
    let exact = steps.iter().filter(|step| step.is_exact()).count();
    let mut worst = 0.0_f32;
    for step in steps {
        let scale = (step.reference.iter()).fold(0.0_f32, |top, logit| top.max(logit.abs()));
        let error = (step.logit - step.reference[step.token as usize]).abs() / scale;
        assert_eq!(step.token, step.best() as u64, "position {}", step.position);
        worst = worst.max(error);
    }
    println!(
        "{name}: {exact} of {} steps exact, worst logit error {worst:.2e}",
        steps.len()
    );
    assert!(worst <= limit, "{name}: {worst:e}");
}

/// Runs the first `layers` layers with a short, a window-long and a longer
/// prompt.
pub fn runs<B: ModelBackend>(
    config: &Value,
    layers: u32,
    mode: NumericsMode,
    device: &Device<B>,
) -> Vec<Step> {
    let tiny = EngineTiny::new(config.clone());
    [1, 8, 30]
        .into_iter()
        .flat_map(|prompt| {
            let (plan, reference) = tiny.first_layers(layers, mode);
            let mut runtime = runtime(&tiny, plan, (device.open)());
            generated(&mut runtime, &reference, prompt, 12)
        })
        .collect()
}

/// What the attention of one position left behind.
pub struct Chosen {
    pub layer: usize,
    pub position: usize,
    pub rows: Vec<u32>,
    pub reference_rows: Vec<u32>,
    pub candidates: Option<Vec<bool>>,
    pub reference_candidates: Option<Vec<bool>>,
}

impl<B: ModelBackend> Fed<B> {
    fn source_caches(&mut self, layer: usize, config: &Value) -> SharedRowCaches {
        let size = |field: &str| match config[field].as_u64() {
            Some(value) => value,
            None => panic!("{field} is not a size"),
        };
        let positions = self.positions.len() as u64;
        let ratio = match config["compress_ratios"][layer].as_u64() {
            Some(ratio) => ratio,
            None => panic!("layer {layer} has no ratio"),
        };
        let mut create = |role, rows, width| {
            let geometry =
                KvCacheGeometry::new(layer as u32, role, rows, 1, width, StoredDType::F32);
            Some(ok(self.runtime.create_kv_cache(geometry)))
        };
        let width = size("head_dim");
        let members = if ratio > 1 {
            create(KvCacheRole::KeyAndValuePlanes, positions, width)
        } else {
            None
        };
        SharedRowCaches {
            members,
            rows: create(KvCacheRole::KeyValue, positions / ratio, width),
            index_keys: create(
                KvCacheRole::KeyValue,
                positions / ratio,
                size("index_head_dim"),
            ),
        }
    }

    /// Runs the attention of every compressing layer over all positions, layer
    /// by layer: a reader then finds its source up to 40 positions ahead, as in
    /// a prompt that is read at once.
    /// `fed` picks the position whose input a layer gets at a position.
    pub fn shared_attention(
        &mut self,
        config: &Value,
        fed: impl Fn(usize, usize) -> usize,
    ) -> (Vec<Compared>, Vec<Chosen>) {
        let mut compared = Vec::new();
        let mut chosen = Vec::new();
        let mut selections = vec![PositionSelections::default(); self.positions.len()];
        let sources: Vec<u64> = match config["kv_source_layers"].as_array() {
            Some(layers) => layers.iter().filter_map(Value::as_u64).collect(),
            None => panic!("no sources"),
        };
        let mut source = None;
        for layer in 2..self.positions[0].layers.len() {
            let owner = sources.contains(&(layer as u64));
            if owner {
                source = Some(self.source_caches(layer, config));
            }
            let Some(rows) = source else {
                panic!("layer {layer} has no source");
            };
            let rows = SharedRowCaches {
                members: rows.members.filter(|_| owner),
                ..rows
            };
            let kind = OperationKind::Attention {
                layer: layer as u32,
            };
            let operation = self.operation(|one| *one == kind);
            let window = self.window_cache(layer);
            for position in 0..self.positions.len() {
                let execution = self.context(Site::Attention, layer, position);
                let source = self.context(Site::Attention, layer, fed(layer, position));
                let activation = self.input(source);
                let input = OperationInput::ActivationWithSharedRows {
                    execution,
                    activation,
                    window,
                    rows,
                };
                let mut output = None;
                for action in ok(self.runtime.next_actions(operation, Some(input), None)) {
                    let selections = &mut selections[position];
                    let outcome = self
                        .runtime
                        .execute_attention_scheduler_action_at(action, selections);
                    output = match ok(outcome) {
                        SchedulerActionOutcome::Executed { activation, .. } => Some(activation),
                        _ => None,
                    };
                }
                ok(self.runtime.evict_activation(activation));
                let Some(output) = output else {
                    panic!("the attention published nothing");
                };
                let engine = self.take(output);
                let expected = &self.positions[position].layers[layer].attention;
                compared.push(Compared {
                    label: format!("layer {layer} attention at {position}"),
                    engine,
                    reference: expected.output.clone(),
                });
                if let (Some(own), Some(reference)) = (
                    selections[position].layer(layer as u32),
                    &expected.selection,
                ) {
                    chosen.push(Chosen {
                        layer,
                        position,
                        rows: own.rows.clone(),
                        reference_rows: reference.rows.iter().map(|row| *row as u32).collect(),
                        candidates: own.candidates.clone(),
                        reference_candidates: reference.candidates.clone(),
                    });
                }
            }
        }
        (compared, chosen)
    }
}

/// Layers 2 to 9: both ratios, shared rows, shared choices, candidate blocks.
/// Returns the outputs and how many choices differ from the reference.
pub fn shared_rows<B: ModelBackend>(config: &Value, device: &Device<B>) -> (Vec<Compared>, usize) {
    let mut fed = Fed::new(config, device, |layer| layer >= 2);
    let (compared, chosen) = fed.shared_attention(config, |_, position| position);
    assert_eq!(chosen.len(), 4 * TINY_TOKENS.len());
    let differing = chosen
        .iter()
        .filter(|one| one.rows != one.reference_rows || one.candidates != one.reference_candidates)
        .inspect(|one| {
            println!(
                "layer {} at {} chose {:?}, the reference {:?}",
                one.layer, one.position, one.rows, one.reference_rows
            );
        })
        .count();
    (compared, differing)
}

/// Position 12 opens a group of two in layer 2. With another input there, the
/// layer changes at 12 to 19, where its window holds the position, and again
/// later, where only the row of the completed group can carry it.
pub fn a_waiting_token_enters_its_group<B: ModelBackend>(config: &Value, device: &Device<B>) {
    const OPENS: usize = 12;
    let window = config["window_size"].as_u64().unwrap_or(0) as usize;
    let mut fed = Fed::new(config, device, |layer| layer >= 2);
    let (compared, chosen) = fed.shared_attention(config, |layer, position| {
        if (layer, position) == (2, OPENS) {
            position - 1
        } else {
            position
        }
    });
    let changed: Vec<usize> = compared[..TINY_TOKENS.len()]
        .iter()
        .enumerate()
        .filter(|(_, one)| one.mismatches() > 0)
        .map(|(position, _)| position)
        .collect();
    assert_eq!(changed.first(), Some(&OPENS));
    assert!(changed.iter().any(|position| *position >= OPENS + window));
    let row = OPENS as u32 / 2;
    let opened = |position: usize| {
        let at = |one: &&Chosen| (one.layer, one.position) == (2, position);
        chosen.iter().find(at).map(|one| one.rows.contains(&row))
    };
    assert_eq!(opened(OPENS), Some(false));
}

/// Feeds the engine a prompt at once and token by token (by keeping its caches
/// between prompts that grow by one token). Both must give the same bits.
pub fn prompt_equals_single_tokens<B: ModelBackend>(
    config: &Value,
    mode: NumericsMode,
    device: &Device<B>,
) {
    let tiny = EngineTiny::new(config.clone());
    prompt_equals_single_tokens_in(|| runtime(&tiny, tiny.plan(mode), (device.open)()));
}

/// The same for the runtimes that `open` makes.
pub fn prompt_equals_single_tokens_in<B: ModelBackend>(open: impl Fn() -> Runtime<B>) {
    let prompt = |length: usize| {
        let tokens = TINY_TOKENS[..length]
            .iter()
            .map(|token| TokenId::new(u64::from(*token)))
            .collect();
        GenerationRequest::from_prompt(ExecutionTraceId::new(43), tokens, 1)
            .with_logits_digests(true)
    };
    let mut stepped = open().with_sequence_reuse(64);
    let mut fresh = open();
    for length in 1..=TINY_TOKENS.len() {
        let step = ok(stepped.generate(prompt(length)));
        assert_eq!(step.reused_prompt_tokens(), length as u64 - 1);
        if ![1, 2, 3, 8, 9, 14, 21, 30, 41].contains(&length) {
            continue;
        }
        let whole = ok(fresh.generate(prompt(length)));
        assert_eq!(whole.reused_prompt_tokens(), 0);
        assert_eq!(
            step.steps()[0].logits_digest(),
            whole.steps()[0].logits_digest(),
            "{length} tokens"
        );
    }
}

/// A conversation that goes back into its own past, also to the middle of a
/// group, equals a fresh run.
pub fn reuse_equals_fresh_runs<B: ModelBackend>(
    config: &Value,
    mode: NumericsMode,
    device: &Device<B>,
) {
    let tiny = EngineTiny::new(config.clone());
    reuse_equals_fresh_runs_in(|| runtime(&tiny, tiny.plan(mode), (device.open)()));
}

/// The same for the runtimes that `open` makes.
pub fn reuse_equals_fresh_runs_in<B: ModelBackend>(open: impl Fn() -> Runtime<B>) {
    let mut kept = open().with_sequence_reuse(64);
    for (shared, changed) in [(30, 0), (17, 5), (12, 9), (21, 1), (3, 20)] {
        let mut tokens: Vec<TokenId> = TINY_TOKENS[..shared]
            .iter()
            .map(|token| TokenId::new(u64::from(*token)))
            .collect();
        tokens.extend((0..changed).map(|index| TokenId::new((index * 7 + shared as u64) % 60)));
        let request = |tokens: &Vec<TokenId>| {
            GenerationRequest::from_prompt(ExecutionTraceId::new(44), tokens.clone(), 6)
                .with_logits_digests(true)
        };
        ok(kept.poison_retained_caches(shared as u64));
        let again = ok(kept.generate(request(&tokens)));
        let mut fresh = open();
        let whole = ok(fresh.generate(request(&tokens)));
        for (a, b) in again.steps().iter().zip(whole.steps()) {
            assert_eq!(a.logits_digest(), b.logits_digest(), "{shared} + {changed}");
        }
    }
}

/// The engine under a config that lacks one limit must differ from the
/// reference that has it. The weights are the same in all of them.
pub fn every_limit_shows<B: ModelBackend>(config: &Value, device: &Device<B>) {
    let tiny = EngineTiny::new(config.clone());
    let tokens: Vec<TokenId> = TINY_TOKENS
        .iter()
        .map(|token| TokenId::new(u64::from(*token)))
        .collect();
    let reference = tiny.oracle(NumericsMode::UpstreamQat);
    let traces = ok(reference.forward(&mut reference.new_state(), &TINY_TOKENS));
    let digest = |edits: &[(&str, u64)], length: usize| {
        let mut edited = config.clone();
        for (field, value) in edits {
            edited[*field] = (*value).into();
        }
        let plan = tiny.plan_as(&edited, NumericsMode::UpstreamQat);
        let mut runtime = runtime(&tiny, plan, (device.open)());
        let trace = ExecutionTraceId::new(45);
        let request = GenerationRequest::from_prompt(trace, tokens[..length].to_vec(), 1);
        let outcome = ok(runtime.generate(request.with_logits_digests(true)));
        outcome.steps()[0].logits_digest()
    };
    let expected = |length: usize| Some(logits_digest(&traces[length - 1].logits));
    let full = tokens.len();
    assert_eq!(digest(&[], full), expected(full));
    for (name, edit) in [
        ("window", ("window_size", 64)),
        ("top-k", ("index_topk", 64)),
        ("candidate blocks", ("candidate_topk_blocks", 64)),
        ("candidate block size", ("candidate_block_size", 1)),
    ] {
        assert_ne!(digest(&[edit], full), expected(full), "{name}");
    }
    // Within every limit, taking it away changes nothing: at 5 positions the
    // window of 8 is open and at most 5 of 6 candidate rows exist.
    let open = [("window_size", 64), ("candidate_topk_blocks", 64)];
    assert_eq!(digest(&open, 5), expected(5));
}

/// Tokens and logits do not depend on how much is read ahead, a failed read
/// while other experts wait for room ends in the error of that read, and the
/// next request reads the expert again.
pub fn read_ahead_limits_change_nothing<B: ModelBackend>(config: &Value, device: &Device<B>) {
    let tiny = EngineTiny::new(config.clone());
    let open = |limit| {
        let plan = tiny.plan(NumericsMode::UpstreamQat);
        runtime(&tiny, plan, (device.open)()).with_read_ahead_bytes(limit)
    };
    let request = |length: usize| {
        let tokens = TINY_TOKENS[..length].iter();
        let tokens = tokens.map(|token| TokenId::new(u64::from(*token)));
        GenerationRequest::from_prompt(ExecutionTraceId::new(45), tokens.collect(), 6)
            .with_logits_digests(true)
    };
    let steps = |runtime: &mut Runtime<B>| -> Vec<_> {
        let outcome = ok(runtime.generate(request(30)));
        let steps = outcome.steps().iter();
        steps
            .map(|step| (step.selected_token(), step.logits_digest()))
            .collect()
    };
    let mut free = open(u64::MAX);
    let expected = steps(&mut free);
    assert_eq!(expected.len(), 6);
    let unbounded = free.read_ahead_peak_bytes();
    let mut tight = open(1);
    assert_eq!(steps(&mut tight), expected);
    let expert = tight.read_ahead_peak_bytes();
    assert!(expert > 0 && unbounded > 2 * expert);
    let mut two = open(2 * expert);
    assert_eq!(steps(&mut two), expected);
    assert_eq!(two.read_ahead_peak_bytes(), 2 * expert);

    let mut broken = open(expert);
    ok(broken.generate(request(1)));
    let files = BrokenFiles::empty(tiny.root());
    // The second request finds the files still broken: it reads again and
    // reports the read, not the failed state the first one left.
    for attempt in ["first", "second"] {
        match broken.generate(request(30)) {
            Ok(_) => panic!("empty files were read"),
            Err(error) => assert_read_error(&error, attempt),
        }
        assert_nothing_left(&broken);
    }
    files.restore();
    assert_eq!(steps(&mut broken), expected);
    assert!(failed_loads(&broken).is_empty());
    assert_eq!(steps(&mut open(expert)), expected);
}

/// The weight files of a checkpoint directory, emptied until restored.
pub struct BrokenFiles(Vec<(Vec<u8>, std::path::PathBuf)>);

impl BrokenFiles {
    pub fn empty(root: &std::path::Path) -> Self {
        let files: Vec<_> = ok(std::fs::read_dir(root))
            .map(|entry| ok(entry).path())
            .filter(|path| path.extension().is_some_and(|name| name == "safetensors"))
            .map(|path| (ok(std::fs::read(&path)), path))
            .collect();
        assert!(!files.is_empty());
        for (_, path) in &files {
            ok(ok(std::fs::OpenOptions::new().write(true).open(path)).set_len(0));
        }
        Self(files)
    }

    pub fn restore(&self) {
        for (bytes, path) in &self.0 {
            ok(std::fs::write(path, bytes));
        }
    }
}

/// The error of a failed checkpoint read, which names the file and the tensor.
pub fn assert_read_error(error: &RuntimeError, attempt: &str) {
    let text = format!("{error:?}");
    for part in ["Checkpoint", ".safetensors", "tensor"] {
        assert!(text.contains(part), "{attempt}: no {part} in {text}");
    }
}

/// The groups whose host load is failed.
pub fn failed_loads<B: ModelBackend>(runtime: &Runtime<B>) -> Vec<WeightGroupId> {
    let failed = TierState::Failed(TierFailure::new(ResidencyTier::Host, FailureKind::Load));
    let groups = runtime.plan().weight_groups().map(|group| group.id());
    groups
        .filter(|group| {
            let state = runtime.residency_state(*group);
            state.is_some_and(|state| state.host() == failed)
        })
        .collect()
}

/// A failed request leaves one failed load and holds nothing for it or for
/// the request.
pub fn assert_nothing_left<B: ModelBackend>(runtime: &Runtime<B>) {
    let failed = failed_loads(runtime);
    assert_eq!(failed.len(), 1, "{failed:?}");
    assert!(runtime.host_store().group(failed[0]).is_none());
    assert!(runtime.device_store().group(failed[0]).is_none());
    assert_eq!(runtime.host_store().reserved_bytes(), 0);
    assert_eq!(runtime.device_store().reserved_bytes(), 0);
    assert_eq!(runtime.activation_store().resident_bytes(), 0);
    assert_eq!(runtime.activation_store().reserved_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().resident_bytes(), 0);
    assert_eq!(runtime.kv_cache_store().reserved_bytes(), 0);
}

/// Tokens and logits do not depend on how many prompt positions are walked
/// together, for prompts shorter and longer than that and behind a reused
/// prefix.
pub fn prompt_lanes_change_nothing<B: ModelBackend>(config: &Value, device: &Device<B>) {
    let tiny = EngineTiny::new(config.clone());
    let steps = |lanes: usize, grouped_from: usize| -> Vec<Vec<_>> {
        let plan = tiny.plan(NumericsMode::UpstreamQat);
        let mut runtime = runtime(&tiny, plan, (device.open)())
            .with_prompt_lanes(lanes)
            .with_grouped_prompt_rows(grouped_from)
            .with_sequence_reuse(64);
        [5, 30, TINY_TOKENS.len()]
            .iter()
            .map(|&length| {
                let tokens = TINY_TOKENS[..length].iter();
                let tokens = tokens.map(|token| TokenId::new(u64::from(*token)));
                let trace = ExecutionTraceId::new(46);
                let request = GenerationRequest::from_prompt(trace, tokens.collect(), 4);
                let outcome = ok(runtime.generate(request.with_logits_digests(true)));
                let steps = outcome.steps().iter();
                steps
                    .map(|step| (step.selected_token(), step.logits_digest()))
                    .collect()
            })
            .collect()
    };
    let one = steps(1, 2);
    assert_eq!(one.iter().map(Vec::len).collect::<Vec<_>>(), [4, 4, 4]);
    for lanes in [3, 8, 64] {
        for grouped_from in [2, usize::MAX] {
            let steps = steps(lanes, grouped_from);
            assert_eq!(steps, one, "{lanes} together, grouped from {grouped_from}");
        }
    }
}

/// Counts the passes over the layers of a prompt and stops after `at` of them.
#[derive(Default)]
pub struct StopAfter {
    pub at: Option<usize>,
    pub passes: usize,
}

impl GenerationObserver for StopAfter {
    fn generated(&mut self, _step: &GenerationStep) -> GenerationControl {
        GenerationControl::Continue
    }

    fn prompt_layer(&mut self) -> GenerationControl {
        self.passes += 1;
        match self.at {
            Some(at) if self.passes >= at => GenerationControl::Stop,
            _ => GenerationControl::Continue,
        }
    }
}

/// A prompt stopped between two layers, behind a reused prefix of three tokens
/// so that no chunk starts at a multiple of the group size: no token, nothing
/// left in the activation store, and with NaN in every dropped row the next
/// prompt equals a fresh runtime's.
pub fn a_stopped_prompt_changes_no_later_one<B: ModelBackend>(config: &Value, device: &Device<B>) {
    const SHARED: usize = 3;
    const LANES: usize = 8;
    let tiny = EngineTiny::new(config.clone());
    let open = || {
        let plan = tiny.plan(NumericsMode::UpstreamQat);
        runtime(&tiny, plan, (device.open)())
            .with_prompt_lanes(LANES)
            .with_grouped_prompt_rows(2)
            .with_sequence_reuse(64)
    };
    let ids = |tokens: &[u32]| -> Vec<TokenId> {
        let tokens = tokens.iter();
        tokens.map(|id| TokenId::new(u64::from(*id))).collect()
    };
    let request = |tokens: &[TokenId]| {
        GenerationRequest::from_prompt(ExecutionTraceId::new(47), tokens.to_vec(), 4)
            .with_logits_digests(true)
    };
    let digests = |runtime: &mut Runtime<B>, tokens: &[TokenId]| -> (u64, Vec<_>) {
        let outcome = ok(runtime.generate(request(tokens)));
        let steps = outcome.steps().iter();
        let steps = steps.map(|step| (step.selected_token(), step.logits_digest()));
        (outcome.reused_prompt_tokens(), steps.collect())
    };
    let whole = ids(&TINY_TOKENS);
    let mut first = whole[..SHARED].to_vec();
    first.push(TokenId::new((whole[SHARED].value() + 1) % 60));
    first.extend_from_slice(&whole[..4]);
    let stopped = &whole[..30];
    let mut different = whole[..14].to_vec();
    different.extend((0..9).map(|index| TokenId::new((index * 7 + 5) % 60)));
    let followers = [stopped.to_vec(), whole.clone(), different];
    let fresh: Vec<_> = followers
        .iter()
        .map(|tokens| digests(&mut open(), tokens).1)
        .collect();

    let mut counted = StopAfter::default();
    let mut runtime = open();
    digests(&mut runtime, &first);
    ok(runtime.generate_observed(request(stopped), &mut counted));
    let passes = counted.passes;
    let chunks = (stopped.len() - 1 - SHARED).div_ceil(LANES);
    assert!(passes > 2 * chunks && passes.is_multiple_of(chunks));
    let each = passes / chunks;

    // The first pass, one within the second chunk, the last of that chunk,
    // the last but one and the last of all.
    for at in [1, each + each / 2, 2 * each, passes - 1, passes] {
        for (tokens, expected) in followers.iter().zip(&fresh) {
            let mut runtime = open();
            digests(&mut runtime, &first);
            let before = runtime.activation_store().resident_bytes();
            let mut observer = StopAfter {
                at: Some(at),
                passes: 0,
            };
            let outcome = ok(runtime.generate_observed(request(stopped), &mut observer));
            assert_eq!(outcome.stop_reason(), GenerationStopReason::Observer);
            assert_eq!(outcome.reused_prompt_tokens(), SHARED as u64);
            assert!(outcome.tokens().is_empty());
            assert_eq!(observer.passes, at);
            let store = runtime.activation_store();
            assert_eq!(store.resident_bytes(), before, "stopped after {at}");
            assert_eq!((store.reserved_bytes(), store.quarantined_bytes()), (0, 0));
            let kept = (SHARED + at / each * LANES).min(stopped.len() - 1);
            assert_eq!(runtime.retained_sequence_tokens(), kept as u64);
            ok(runtime.poison_retained_caches(u64::MAX));
            let (reused, steps) = digests(&mut runtime, tokens);
            let shared = tokens.iter().zip(stopped).take_while(|(a, b)| a == b);
            assert_eq!(reused, (kept.min(shared.count())) as u64);
            assert_eq!(&steps, expected, "stopped after {at} of {passes}");
        }
    }
}
