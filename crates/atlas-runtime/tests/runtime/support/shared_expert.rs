use super::*;

pub(super) const INPUT: [f32; 2] = [1., 2.];
pub(super) const SHARED_GROUP: u64 = 5;
pub(super) const SELECTED_ORDINALS: [usize; 3] = [1, 3, 0];

// Shared projections as E4M3 codes. Row 1 of the down projection is exactly
// twice row 0, so the output row is `[s, 2 * s]` bit for bit.
const SHARED_GATE: [u8; 6] = [0x38, 0x30, 0x28, 0xb8, 0x00, 0x44];
const SHARED_UP: [u8; 6] = [0x38, 0x34, 0x40, 0x30, 0xbc, 0x00];
const SHARED_DOWN: [u8; 6] = [0x38, 0x30, 0x3c, 0x40, 0x38, 0x44];
const GATE_SCALE: u8 = 127;
const UP_SCALE: u8 = 128;

#[derive(Clone, Copy, Debug)]
pub(super) struct Spec {
    pub(super) shared: bool,
    pub(super) down_scale: u8,
    pub(super) targets: [f32; 3],
    pub(super) clamp: f32,
    pub(super) capacity: u64,
    pub(super) stage_shared: bool,
}

impl Spec {
    /// Ordinal 0 dominates (1.5), ordinals 1 and 3 are each 0.375 ulp of it, and
    /// the shared output is tiny: ascending ordinal order and rank order differ
    /// in the last bit.
    pub(super) fn ordering(shared: bool) -> Self {
        Self {
            shared,
            down_scale: 100,
            targets: [1.5, 0.75 * 2_f32.powi(-24), 0.75 * 2_f32.powi(-24)],
            clamp: 0.,
            capacity: 160,
            stage_shared: true,
        }
    }
    pub(super) fn lifecycle() -> Self {
        Self::ordering(true)
    }
    /// The shared output dominates and each routed contribution is 0.375 ulp of
    /// it: added last the routed sum survives, added first it vanishes.
    pub(super) fn shared_dominates() -> Self {
        let mut spec = Self::ordering(true);
        spec.down_scale = 127;
        let shared = shared_output(&spec)[0];
        let ulp = f32::from_bits(shared.abs().to_bits() + 1) - shared.abs();
        let tiny = 0.375 * ulp;
        spec.targets = [tiny; 3];
        spec
    }
}

fn e4m3(code: u8) -> f32 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f32::from(code & 7);
    let magnitude = if exponent == 0 {
        mantissa / 8. * 2_f32.powi(-6)
    } else {
        (1. + mantissa / 8.) * 2_f32.powi(exponent - 7)
    };
    if code & 0x80 != 0 {
        -magnitude
    } else {
        magnitude
    }
}
fn e8m0(code: u8) -> f32 {
    2_f32.powi(i32::from(code) - 127)
}
fn oracle_silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
fn oracle_swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    let (gate, up) = if limit > 0. {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    oracle_silu(gate) * up
}
fn dense(x: &[f32], weights: &[f32], columns: usize) -> Vec<f32> {
    weights
        .chunks(columns)
        .map(|row| {
            let mut sum = 0_f32;
            for (a, b) in x.iter().zip(row) {
                sum += a * b;
            }
            sum
        })
        .collect()
}
/// One 128-wide block: the partial sum is scaled once, then accumulated.
fn block_scaled(x: &[f32], codes: &[u8], scale: u8, columns: usize) -> Vec<f32> {
    codes
        .chunks(columns)
        .map(|row| {
            let mut partial = 0_f32;
            for (a, code) in x.iter().zip(row) {
                partial += a * e4m3(*code);
            }
            let mut accumulator = 0_f32;
            accumulator += partial * e8m0(scale);
            accumulator
        })
        .collect()
}

pub(super) fn routed_weights(ordinal: usize) -> [Vec<f32>; 3] {
    [
        vec![1., 0., 0., 0., 0., 0.],
        vec![2. + ordinal as f32, 0., 0., 0., 0., 0.],
        vec![1., 0., 0., 2., 0., 0.],
    ]
}
fn routed_unweighted(ordinal: usize, limit: f32) -> Vec<f32> {
    let [gate, up, down] = routed_weights(ordinal);
    let gate = dense(&INPUT, &gate, 2);
    let up = dense(&INPUT, &up, 2);
    let hidden: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| oracle_swiglu(*g, *u, limit))
        .collect();
    dense(&hidden, &down, 3)
}
fn routed_weight(ordinal: usize, target: f32, limit: f32) -> f32 {
    target / routed_unweighted(ordinal, limit)[0]
}
fn routed_contribution(ordinal: usize, weight: f32, limit: f32) -> Vec<f32> {
    routed_unweighted(ordinal, limit)
        .into_iter()
        .map(|v| v * weight)
        .collect()
}
pub(super) fn shared_output(spec: &Spec) -> Vec<f32> {
    let gate: Vec<f32> = block_scaled(&INPUT, &SHARED_GATE, GATE_SCALE, 2);
    let up: Vec<f32> = block_scaled(&INPUT, &SHARED_UP, UP_SCALE, 2);
    let hidden: Vec<f32> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| oracle_swiglu(*g, *u, spec.clamp))
        .collect();
    block_scaled(&hidden, &SHARED_DOWN, spec.down_scale, 3)
}

pub(super) fn rank_weights(spec: &Spec) -> [f32; 3] {
    let target = |ordinal: usize| match ordinal {
        0 => spec.targets[0],
        1 => spec.targets[1],
        _ => spec.targets[2],
    };
    SELECTED_ORDINALS.map(|ordinal| routed_weight(ordinal, target(ordinal), spec.clamp))
}

pub(super) struct Expected {
    pub(super) shared: Vec<f32>,
    pub(super) ascending: Vec<f32>,
    pub(super) rank_order: Vec<f32>,
    pub(super) shared_first: Vec<f32>,
}

pub(super) fn expected(spec: &Spec) -> Expected {
    let weights = rank_weights(spec);
    let by_rank: Vec<(usize, Vec<f32>)> = SELECTED_ORDINALS
        .iter()
        .zip(weights)
        .map(|(ordinal, weight)| (*ordinal, routed_contribution(*ordinal, weight, spec.clamp)))
        .collect();
    let mut ascending_order = by_rank.clone();
    ascending_order.sort_by_key(|(ordinal, _)| *ordinal);
    let shared = shared_output(spec);
    let sum = |first: Option<&Vec<f32>>, routed: &[(usize, Vec<f32>)], last: Option<&Vec<f32>>| {
        let mut y = vec![0_f32; 2];
        for part in first
            .into_iter()
            .chain(routed.iter().map(|(_, v)| v))
            .chain(last)
        {
            for (slot, value) in y.iter_mut().zip(part) {
                *slot += value;
            }
        }
        y
    };
    let shared_last = if spec.shared { Some(&shared) } else { None };
    Expected {
        ascending: sum(None, &ascending_order, shared_last),
        rank_order: sum(None, &by_rank, shared_last),
        shared_first: sum(shared_last, &ascending_order, None),
        shared,
    }
}

pub(super) fn shared_fixture(
    spec: Spec,
    faults: ReferenceFaultPlan,
) -> (
    tempfile::TempDir,
    Runtime<ReferenceDeviceMemory>,
    ActivationId,
    RoutingDecision,
) {
    let d = ok(tempfile::tempdir());
    let path = d.path().join("shared.safetensors");
    let mut tensors = vec![];
    let mut groups = vec![];
    let mut fields = vec![];
    let mut data: Vec<u8> = vec![];
    let mut add = |name: String,
                   shape: Vec<u64>,
                   dtype: (&str, StoredDType),
                   quantization: Option<QuantizationMetadata>,
                   payload: Vec<u8>| {
        let id = TensorId::from_name(&name);
        let start = data.len();
        data.extend(payload);
        fields.push(format!(
            "\"{name}\":{{\"dtype\":\"{}\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            dtype.0,
            data.len()
        ));
        tensors.push(TensorSpec::new(id, name, shape, dtype.1, quantization));
        id
    };
    let f32_type = ("F32", StoredDType::F32);
    let embedding = add(
        "embedding".into(),
        vec![1, 2],
        f32_type,
        None,
        bytes(&INPUT),
    );
    groups.push(WeightGroup::new(
        WeightGroupId::new(0),
        WeightGroupKind::Embedding,
        vec![WeightGroupMember::new(embedding, TensorRole::Weight)],
    ));
    let roles = [
        TensorRole::ExpertGateWeight,
        TensorRole::ExpertUpWeight,
        TensorRole::ExpertDownWeight,
    ];
    for ordinal in 0..4_usize {
        let mut members = vec![];
        for (i, (role, values)) in roles.into_iter().zip(routed_weights(ordinal)).enumerate() {
            let id = add(
                format!("expert{ordinal}.{i}"),
                if i == 2 { vec![2, 3] } else { vec![3, 2] },
                f32_type,
                None,
                bytes(&values),
            );
            members.push(WeightGroupMember::new(id, role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(ordinal as u64 + 1),
            WeightGroupKind::Expert {
                layer: 0,
                expert: ordinal as u32,
            },
            members,
        ));
    }
    if spec.shared {
        let mut members = vec![];
        for (name, role, scale_role, shape, codes, scale) in [
            (
                "w1",
                TensorRole::ExpertGateWeight,
                TensorRole::ExpertGateScale,
                vec![3, 2],
                SHARED_GATE,
                GATE_SCALE,
            ),
            (
                "w3",
                TensorRole::ExpertUpWeight,
                TensorRole::ExpertUpScale,
                vec![3, 2],
                SHARED_UP,
                UP_SCALE,
            ),
            (
                "w2",
                TensorRole::ExpertDownWeight,
                TensorRole::ExpertDownScale,
                vec![2, 3],
                SHARED_DOWN,
                spec.down_scale,
            ),
        ] {
            let scale_name = format!("shared.{name}.scale");
            let weight = add(
                format!("shared.{name}.weight"),
                shape,
                ("F8_E4M3", StoredDType::F8E4M3),
                Some(QuantizationMetadata::new_block(
                    [128, 128],
                    Some(TensorId::from_name(&scale_name)),
                )),
                codes.to_vec(),
            );
            let scale = add(
                scale_name,
                vec![1, 1],
                ("F8_E8M0", StoredDType::F8E8M0),
                None,
                vec![scale],
            );
            members.push(WeightGroupMember::new(weight, role));
            members.push(WeightGroupMember::new(scale, scale_role));
        }
        groups.push(WeightGroup::new(
            WeightGroupId::new(SHARED_GROUP),
            WeightGroupKind::SharedExpert { layer: 0 },
            members,
        ));
    }
    let mut expert = ok(ExpertPlan::new(
        2,
        3,
        spec.clamp,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::AfterDown,
    ));
    if spec.shared {
        expert = expert.with_shared_group(WeightGroupId::new(SHARED_GROUP));
    }
    let plan = ok(ModelPlan::new(
        "shared-expert",
        tensors,
        groups,
        vec![
            Operation::new(OperationKind::Embedding, vec![WeightGroupId::new(0)]),
            Operation::with_routed_weights(
                OperationKind::SparseExperts { layer: 0 },
                if spec.shared {
                    vec![WeightGroupId::new(SHARED_GROUP)]
                } else {
                    vec![]
                },
                (1..=4).map(WeightGroupId::new).collect(),
                3,
            )
            .with_expert_execution(expert),
        ],
    ));
    let header = format!("{{{}}}", fields.join(","));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(data);
    ok(std::fs::write(&path, file));
    let mut r = ok(Runtime::new(
        plan,
        ok(CheckpointIndex::open(CheckpointSource::SingleFile(path))),
        HostStoreCapacity::new(512),
        ok(RuntimeDeviceCapacity::new(
            DeviceStoreCapacity::new(512),
            ActivationStoreCapacity::new(spec.capacity),
        )),
        ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(512 + spec.capacity, faults),
    ));
    let mut input = None;
    for action in ok(r.next_actions(
        0,
        Some(OperationInput::Token {
            execution: context(0),
        }),
        None,
    )) {
        if let SchedulerActionOutcome::Executed { activation, .. } =
            ok(r.execute_embedding_scheduler_action(action))
        {
            input = Some(activation);
        }
    }
    let weights = rank_weights(&spec);
    let decision = RoutingDecision::new(
        SELECTED_ORDINALS
            .iter()
            .zip(weights)
            .enumerate()
            .map(|(rank, (ordinal, weight))| {
                ExpertSelection::new(
                    WeightGroupId::new(*ordinal as u64 + 1),
                    rank,
                    (3 - rank) as f32,
                    Some(weight),
                )
            })
            .collect(),
    );
    let mut staged: Vec<u64> = SELECTED_ORDINALS.iter().map(|o| *o as u64 + 1).collect();
    if spec.shared && spec.stage_shared {
        staged.push(SHARED_GROUP);
    }
    for group in staged {
        for action in [
            SchedulerAction::EnsureHost {
                group: WeightGroupId::new(group),
                operation_index: 1,
                execution: context(0),
            },
            SchedulerAction::EnsureDevice {
                group: WeightGroupId::new(group),
                operation_index: 1,
                execution: context(0),
            },
        ] {
            ok(r.execute_scheduler_action(action));
        }
    }
    (d, r, input.expect("input"), decision)
}

pub(super) fn output_words(
    r: &Runtime<ReferenceDeviceMemory>,
    outcome: SchedulerActionOutcome,
) -> Vec<f32> {
    match outcome {
        SchedulerActionOutcome::Executed { activation, .. } => read(r, activation)
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => panic!("{other:?}"),
    }
}
