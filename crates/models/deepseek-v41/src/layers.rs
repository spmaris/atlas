use atlas_core::{
    EngramPlan, ExpertPlan, HyperConnectionPlan, HyperConnectionSite, Operation, OperationKind,
    PlanError, PreMixTiming, RoutingPlan, RoutingScore, RoutingWeightNormalization,
    RoutingWeightPlacement, RoutingWeightSource, ScoredRoutingPlan, SumEpsilon, TensorRole,
    WeightGroupKind,
};
use atlas_model_api::ModelError;

use crate::{
    attention::{attention_plan, attention_tensors},
    config::TextConfig,
    declare::{Declaration, Declared, ENGRAM_GATE, bf16, f32, fp8},
    engram::hash_multipliers,
};

/// Added to the sum of the selected scores (`Gate.forward` of the reference; not
/// a config field).
const ROUTING_SUM_EPSILON: f32 = 1e-20;

const PROJECTIONS: [(&str, [TensorRole; 2]); 3] = [
    (
        "w1",
        [TensorRole::ExpertGateWeight, TensorRole::ExpertGateScale],
    ),
    (
        "w3",
        [TensorRole::ExpertUpWeight, TensorRole::ExpertUpScale],
    ),
    (
        "w2",
        [TensorRole::ExpertDownWeight, TensorRole::ExpertDownScale],
    ),
];

/// The logical shape of an expert projection.
fn projection_shape(config: &TextConfig, projection: &str) -> [u64; 2] {
    let hidden = u64::from(config.hidden_size);
    let intermediate = u64::from(config.moe_intermediate_size);
    if projection == "w2" {
        [hidden, intermediate]
    } else {
        [intermediate, hidden]
    }
}

fn stream_mix_tensors(config: &TextConfig, layer: u32, site: HyperConnectionSite) -> Vec<Declared> {
    let label = match site {
        HyperConnectionSite::Attention => "attn",
        HyperConnectionSite::FeedForward => "ffn",
    };
    let hidden = u64::from(config.hidden_size);
    let streams = u64::from(config.hc_mult);
    let mix = (streams + 2) * streams;
    let prefix = format!("layers.{layer}.hc_{label}");
    vec![
        f32(
            format!("{prefix}_fn"),
            &[mix, streams * hidden],
            TensorRole::Weight,
        ),
        f32(format!("{prefix}_base"), &[mix], TensorRole::Auxiliary),
        f32(format!("{prefix}_scale"), &[3], TensorRole::Auxiliary),
        bf16(
            format!("layers.{layer}.{label}_norm.weight"),
            &[hidden],
            TensorRole::Normalization,
        ),
    ]
}

/// Appends the operations of `layer`: the Engram lookup if it has one, then
/// attention and experts, each between a stream mix and a stream combine.
pub(crate) fn append_layer(
    config: &TextConfig,
    layer: u32,
    engram_buckets: Option<Vec<u64>>,
    declaration: &mut Declaration<'_>,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    if let Some(buckets) = engram_buckets {
        match append_engram(config, layer, buckets, declaration, operations) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
    }
    let streams = match HyperConnectionPlan::new(
        config.hc_mult,
        u64::from(config.hidden_size),
        config.hc_sinkhorn_iters,
        config.rms_norm_eps,
        config.hc_eps,
        config.rms_norm_eps,
    ) {
        Ok(value) => value.with_pre_mix_timing(PreMixTiming::PreviousSublayer),
        Err(source) => {
            return Err(ModelError::Plan(PlanError::HyperConnection {
                operation: operations.len(),
                source,
            }));
        }
    };
    for site in [
        HyperConnectionSite::Attention,
        HyperConnectionSite::FeedForward,
    ] {
        let mix = match declaration.group(
            WeightGroupKind::HyperConnection { layer, site },
            stream_mix_tensors(config, layer, site),
        ) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        operations.push(Operation::with_stream_mix(layer, site, mix, streams));
        let sublayer = match site {
            HyperConnectionSite::Attention => {
                append_attention(config, layer, declaration, operations)
            }
            HyperConnectionSite::FeedForward => {
                append_experts(config, layer, declaration, operations)
            }
        };
        match sublayer {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        operations.push(Operation::with_stream_combine(layer, site, streams));
    }
    Ok(())
}

fn append_attention(
    config: &TextConfig,
    layer: u32,
    declaration: &mut Declaration<'_>,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    let group = match declaration.group(
        WeightGroupKind::Attention { layer },
        attention_tensors(config, layer),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match attention_plan(config, layer, operations.len()) {
        Ok(plan) => {
            operations.push(Operation::with_attention(layer, group, plan));
            Ok(())
        }
        Err(error) => Err(error),
    }
}

fn append_experts(
    config: &TextConfig,
    layer: u32,
    declaration: &mut Declaration<'_>,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    let hidden = u64::from(config.hidden_size);
    let experts = u64::from(config.n_routed_experts);
    let router = match declaration.group(
        WeightGroupKind::Router { layer },
        vec![
            bf16(
                format!("layers.{layer}.ffn.gate.weight"),
                &[experts, hidden],
                TensorRole::Weight,
            ),
            f32(
                format!("layers.{layer}.ffn.gate.bias"),
                &[experts],
                TensorRole::RouterSelectionBias,
            ),
        ],
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    // Ascending expert index: the plan requires it, because the routed outputs
    // are summed in candidate order.
    let mut candidates = Vec::with_capacity(config.n_routed_experts as usize);
    for expert in 0..config.n_routed_experts {
        let tensors = PROJECTIONS.map(|(projection, roles)| Declared::Fp4 {
            stem: format!("layers.{layer}.ffn.experts.{expert}.{projection}"),
            shape: projection_shape(config, projection),
            roles,
        });
        match declaration.group(WeightGroupKind::Expert { layer, expert }, tensors.into()) {
            Ok(value) => candidates.push(value),
            Err(error) => return Err(error),
        }
    }
    let shared_tensors = PROJECTIONS.map(|(projection, roles)| {
        fp8(
            format!("layers.{layer}.ffn.shared_experts.{projection}"),
            projection_shape(config, projection),
            roles,
        )
    });
    let shared = match declaration.group(
        WeightGroupKind::SharedExpert { layer },
        shared_tensors.into(),
    ) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let top_k = config.num_experts_per_tok as usize;
    let normalization = match SumEpsilon::new(ROUTING_SUM_EPSILON) {
        Ok(value) => RoutingWeightNormalization::SumWithEpsilon(value),
        Err(source) => {
            return Err(ModelError::Plan(PlanError::Routing {
                operation: operations.len(),
                source,
            }));
        }
    };
    let routing = match ScoredRoutingPlan::new(
        hidden,
        candidates.clone(),
        top_k,
        RoutingScore::SqrtSoftplus,
        true,
        normalization,
        config.routed_scaling_factor,
    ) {
        Ok(value) => RoutingPlan::Scored(value),
        Err(source) => {
            return Err(ModelError::Plan(PlanError::Routing {
                operation: operations.len(),
                source,
            }));
        }
    };
    operations.push(Operation::with_routing(layer, router, routing));
    let expert = match ExpertPlan::new(
        hidden,
        u64::from(config.moe_intermediate_size),
        config.swiglu_limit,
        RoutingWeightSource::Normalized,
        RoutingWeightPlacement::BeforeDown,
    ) {
        Ok(value) => value.with_shared_group(shared),
        Err(source) => {
            return Err(ModelError::Plan(PlanError::Expert {
                operation: operations.len(),
                source,
            }));
        }
    };
    operations.push(
        Operation::with_routed_weights(
            OperationKind::SparseExperts { layer },
            vec![shared],
            candidates,
            top_k,
        )
        .with_expert_execution(expert),
    );
    Ok(())
}

fn append_engram(
    config: &TextConfig,
    layer: u32,
    buckets: Vec<u64>,
    declaration: &mut Declaration<'_>,
    operations: &mut Vec<Operation>,
) -> Result<(), ModelError> {
    let hidden = u64::from(config.hidden_size);
    let streams = u64::from(config.hc_mult);
    let row_width = u64::from(config.engram_head_dim);
    let rows: u64 = buckets.iter().sum();
    let embed_dim = buckets.len() as u64 * row_width;
    let prefix = format!("layers.{layer}.engram");
    let (table, table_scale) =
        match declaration.table(&format!("{prefix}.embed"), [rows, row_width]) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
    let mut tensors = vec![fp8(
        format!("{prefix}.wkv"),
        [(streams + 1) * hidden, embed_dim],
        [
            TensorRole::EngramKeyValueWeight,
            TensorRole::EngramKeyValueScale,
        ],
    )];
    let gate_shape = [streams, hidden];
    let gate = format!("layers.{layer}.{ENGRAM_GATE}");
    if declaration.holds(&gate) {
        tensors.push(f32(gate, &gate_shape, TensorRole::EngramGateWeight));
    } else {
        for (name, role) in [
            ("q_weight", TensorRole::EngramQueryWeight),
            ("k_weight", TensorRole::EngramKeyWeight),
        ] {
            tensors.push(bf16(format!("{prefix}.{name}"), &gate_shape, role));
        }
    }
    let group = match declaration.group(WeightGroupKind::NgramEmbedding { layer }, tensors) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    let multipliers = match hash_multipliers(config, layer) {
        Ok(value) => value,
        Err(error) => return Err(error),
    };
    match EngramPlan::new(
        config.hc_mult,
        hidden,
        config.engram_max_ngram_size,
        config.engram_n_heads,
        row_width,
        buckets,
        multipliers,
        config.engram_compressed_vocab_size,
        config.engram_pad_token_id,
        config.rms_norm_eps,
        table,
        table_scale,
    ) {
        Ok(plan) => {
            operations.push(Operation::with_engram(layer, group, plan));
            Ok(())
        }
        Err(source) => Err(ModelError::Plan(PlanError::Ngram {
            operation: operations.len(),
            source,
        })),
    }
}
