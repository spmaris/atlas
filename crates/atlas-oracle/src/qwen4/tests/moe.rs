use super::super::math::{Mat, Precision, Summation};
use super::super::moe::{ExpertMat, ExpertWeights, MoeWeights, expert_byte_range, moe_step, route};
use super::super::weights::{load_expert, load_mat};
use super::{assert_close, tiny_config};
use crate::safetensors::{Checkpoint, TensorSpec, write_safetensors};

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| crate::formats::f32_to_bf16_bits(*v).to_le_bytes())
        .collect()
}

#[test]
fn router_softmaxes_then_takes_top_k_then_renormalises() {
    // Tie between ids 1 and 3: the lower id comes first.
    let (ids, w) = route(&[1.0, 3.0, 2.0, 3.0], 2, true, Precision::F32);
    assert_eq!(ids, [1, 3]);
    assert_close(&w, &[0.5, 0.5], 1e-6);
    let (ids, w) = route(&[1.0, 3.0, 2.0, 3.0], 3, true, Precision::F32);
    assert_eq!(ids, [1, 3, 2]);
    let e = [1.0, 1.0, (-1.0_f32).exp()];
    let total: f32 = e.iter().sum();
    assert_close(&w, &[e[0] / total, e[1] / total, e[2] / total], 1e-6);
}

#[test]
fn router_without_renormalisation_keeps_global_probabilities() {
    let (_, w) = route(&[0.0, 0.0, 0.0, 0.0], 2, false, Precision::F32);
    assert_close(&w, &[0.25, 0.25], 1e-6);
    let (_, w) = route(&[0.0, 0.0, 0.0, 0.0], 2, true, Precision::F32);
    assert_close(&w, &[0.5, 0.5], 1e-6);
}

#[test]
fn expert_slices_address_the_fused_tensors() {
    assert_eq!(expert_byte_range(3, 4, 5), (120, 40));
    assert_eq!(expert_byte_range(0, 1024, 2048), (0, 1024 * 2048 * 2));
}

#[test]
fn load_expert_reads_only_its_byte_range() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = tiny_config(&|_| {}); // 3 experts, hidden 4, inter 2
    let gu: Vec<f32> = (0..3 * 4 * 4).map(|i| i as f32).collect();
    let dn: Vec<f32> = (0..3 * 4 * 2).map(|i| 100.0 + i as f32).collect();
    let gu_name = "model.language_model.layers.1.mlp.experts.gate_up_proj";
    let dn_name = "model.language_model.layers.1.mlp.experts.down_proj";
    let specs = [
        TensorSpec::new(gu_name, "BF16", vec![3, 4, 4], bf16_bytes(&gu)),
        TensorSpec::new(dn_name, "BF16", vec![3, 4, 2], bf16_bytes(&dn)),
    ];
    write_safetensors(&dir.path().join("s.safetensors"), &specs).unwrap();
    let index =
        serde_json::json!({"weight_map": {gu_name: "s.safetensors", dn_name: "s.safetensors"}});
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
    let ck = Checkpoint::open(dir.path()).unwrap();
    let e = load_expert(&ck, &cfg, 1, 2).unwrap();
    let back = |m: &ExpertMat| -> Vec<f32> {
        let ExpertMat::Bf16(m) = m else {
            panic!("bf16 expert expected")
        };
        m.data
            .iter()
            .map(|b| crate::formats::bf16_to_f32(*b))
            .collect()
    };
    assert_eq!(back(&e.gate_up), gu[32..48]);
    assert_eq!(back(&e.down), dn[16..24]);
}

#[test]
fn routed_experts_run_in_ascending_id_order_and_shared_expert_is_gated() {
    let cfg = tiny_config(&|_| {});
    let zeros = |r, c| Mat::from_f32(r, c, &vec![0.0; r * c]);
    let mut router = vec![0.0; 3 * 4];
    router[2 * 4] = 1.0; // expert 2 is the favourite
    router[0] = 0.5; // then expert 0
    let w = MoeWeights {
        router: Mat::from_f32(3, 4, &router),
        shared_gate: zeros(2, 4),
        shared_up: zeros(2, 4),
        shared_down: zeros(4, 2),
        shared_expert_gate: zeros(1, 4),
    };
    let mut order = Vec::new();
    let out = moe_step(&cfg, &w, &[1.0, 0.0, 0.0, 0.0], Precision::F32, &mut |e| {
        order.push(e);
        Ok(ExpertWeights {
            gate_up: ExpertMat::Bf16(zeros(4, 4)),
            down: ExpertMat::Bf16(zeros(4, 2)),
        })
    })
    .unwrap();
    assert_eq!(order, [0, 2]);
    assert_eq!(out.router_ids, [2, 0]); // descending probability
    assert_eq!(out.out, [0.0; 4]);
    assert_eq!(out.router_logits.len(), 3);
}

#[test]
fn shared_expert_is_scaled_by_its_sigmoid_gate() {
    let cfg = tiny_config(&|_| {});
    let z = |r, c| Mat::from_f32(r, c, &vec![0.0; r * c]);
    let x = [1.0, 0.0, 0.0, 0.0];
    // shared gate/up pick x[0] = 1: glu = silu(1) * 1 per unit; down sums both units.
    let mut pick = vec![0.0; 2 * 4];
    pick[0] = 1.0;
    pick[4] = 1.0;
    let mut gate_row = vec![0.0; 4];
    gate_row[0] = 2.0; // shared_expert_gate = sigmoid(2)
    let w = MoeWeights {
        router: z(3, 4),
        shared_gate: Mat::from_f32(2, 4, &pick),
        shared_up: Mat::from_f32(2, 4, &pick),
        shared_down: Mat::from_f32(4, 2, &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        shared_expert_gate: Mat::from_f32(1, 4, &gate_row),
    };
    let out = moe_step(&cfg, &w, &x, Precision::F32, &mut |_| {
        Ok(ExpertWeights {
            gate_up: ExpertMat::Bf16(z(4, 4)),
            down: ExpertMat::Bf16(z(4, 2)),
        })
    })
    .unwrap();
    let silu1 = 1.0 / (1.0 + (-1.0_f32).exp());
    let sig2 = 1.0 / (1.0 + (-2.0_f32).exp());
    assert_close(&out.out, &[2.0 * silu1 * sig2, 0.0, 0.0, 0.0], 1e-5);
}

#[test]
fn load_mat_takes_the_int8_form_when_the_index_has_a_qweight() {
    let dir = tempfile::tempdir().unwrap();
    let codes: Vec<i8> = vec![-127, 0, 5, 127, 3, -3];
    let scales = [0.5_f32, 2.0];
    let specs = [
        TensorSpec::new(
            "a.qweight",
            "I8",
            vec![2, 3],
            codes.iter().map(|c| *c as u8).collect(),
        ),
        TensorSpec::new(
            "a.scales",
            "F32",
            vec![2],
            scales.iter().flat_map(|s| s.to_le_bytes()).collect(),
        ),
        TensorSpec::new("b.weight", "BF16", vec![1, 2], bf16_bytes(&[1.0, 2.0])),
    ];
    write_safetensors(&dir.path().join("s.safetensors"), &specs).unwrap();
    let names = ["a.qweight", "a.scales", "b.weight"];
    let map: serde_json::Map<String, serde_json::Value> = names
        .iter()
        .map(|n| ((*n).to_owned(), serde_json::json!("s.safetensors")))
        .collect();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": map }).to_string(),
    )
    .unwrap();
    let ck = Checkpoint::open(dir.path()).unwrap();
    let m = load_mat(&ck, "a.weight", 2, 3).unwrap();
    assert!(m.is_int8());
    let x = [1.0_f32, 2.0, 4.0];
    assert_eq!(
        m.matvec_raw(0, 2, &x, Summation::Sequential),
        [-53.5, 242.0]
    );
    let b = load_mat(&ck, "b.weight", 1, 2).unwrap();
    assert!(!b.is_int8());
    assert_eq!(b.data.len(), 2);
    assert!(load_mat(&ck, "a.weight", 3, 2).is_err());
}
