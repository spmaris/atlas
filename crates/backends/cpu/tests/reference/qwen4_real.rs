//! Real-checkpoint run of the Qwen4 kernels through one full layer, teacher
//! forced from the numpy dumps. Ignored by default; needs a Qwen4 checkpoint
//! (`ATLAS_QWEN4_ROOT`, default `models/Qwen4-35B-A3B-OBLITERATED`) and
//! `ATLAS_QWEN4_DUMPS` holding `raw-bf16/`. Run in release.
use std::collections::HashMap;
use std::path::PathBuf;

use crate::support::{allocation, assert_bits, bytes, floats};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_oracle::qwen4::config::{LayerKind, Qwen4Config};
use atlas_oracle::qwen4::moe::route;
use atlas_oracle::qwen4::weights::read_ple_rows;
use atlas_oracle::qwen4::{Precision, Qwen4Model, StageData};
use atlas_oracle::safetensors::Checkpoint;
use atlas_testkit::ok;

const P: ActivationPrecision = ActivationPrecision::Bf16;
const PREFIX: &str = "model.language_model.";
const STEPS: usize = 6;
type Alloc = ReferenceAllocation;

fn v(a: &Alloc) -> DeviceAllocationView<'_, Alloc> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}
fn vm(a: &mut Alloc) -> DeviceAllocationViewMut<'_, Alloc> {
    let n = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, n))
}

fn read_npy(path: &std::path::Path) -> Vec<f32> {
    let raw = std::fs::read(path).expect("npy");
    let (len, start) = match raw[6] {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10),
        _ => (
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize,
            12,
        ),
    };
    let header = String::from_utf8_lossy(&raw[start..start + len]).to_string();
    let data = &raw[start + len..];
    if header.contains("<i4") {
        return data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as f32)
            .collect();
    }
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bf16_ulp(x: f32) -> f32 {
    2.0_f32.powf(x.abs().max(f32::MIN_POSITIVE).log2().floor() - 7.0)
}

struct Ctx {
    b: ReferenceDeviceMemory,
    ck: Checkpoint,
    cfg: Qwen4Config,
    cache: HashMap<String, Alloc>,
}

impl Ctx {
    fn ensure(&mut self, name: &str) {
        if !self.cache.contains_key(name) {
            let raw = self.ck.read_all(name).expect("tensor");
            let a = allocation(&mut self.b, &raw);
            self.cache.insert(name.to_owned(), a);
        }
    }
    fn up(&mut self, x: &[f32]) -> Alloc {
        allocation(&mut self.b, &bytes(x))
    }
    fn zeros(&mut self, n: usize) -> Alloc {
        allocation(&mut self.b, &vec![0; n * 4])
    }
    fn zero_bytes(&mut self, n: usize) -> Alloc {
        allocation(&mut self.b, &vec![0; n])
    }
    fn read(&mut self, a: &Alloc, n: usize) -> Vec<f32> {
        ok(self.b.wait());
        floats(&ok(self.b.read_allocation_bytes(a, 0, n as u64 * 4)))
    }
    fn lin_alloc(
        &mut self,
        w: &Alloc,
        row0: usize,
        x: &[f32],
        rows: usize,
        cols: usize,
    ) -> Vec<f32> {
        let xa = self.up(x);
        let mut out = self.zeros(rows);
        let span = ok(DeviceAllocationView::new(
            w,
            (row0 * cols * 2) as u64,
            (rows * cols * 2) as u64,
        ));
        ok(self.b.execute_sequential_linear(
            v(&xa),
            span,
            None,
            cols as u64,
            rows as u64,
            StoredDType::Bf16,
            P,
            vm(&mut out),
        ));
        self.read(&out, rows)
    }
    fn lin(&mut self, name: &str, x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        self.ensure(name);
        let w = self.cache.remove(name).expect("cached");
        let out = self.lin_alloc(&w, 0, x, rows, cols);
        self.cache.insert(name.to_owned(), w);
        out
    }
    fn hyper_geometry(&self) -> LowRankHyperGeometry {
        let c = &self.cfg;
        ok(LowRankHyperGeometry::new(
            c.hc_count as u64,
            c.hidden as u64,
            c.hc_lowrank as u64,
            c.eps,
            P,
            StoredDType::Bf16,
        ))
    }
    fn mix(&mut self, site: &str, h: &[f32], inject: bool) -> (Vec<f32>, Vec<f32>) {
        let names: Vec<String> = ["hc_norm", "input_mix_weight_down", "input_mix_weight_up"]
            .iter()
            .map(|n| format!("{site}.{n}.weight"))
            .collect();
        let inj = format!("{site}.block_inject_weight.weight");
        for n in names.iter().chain([&inj]) {
            self.ensure(n);
        }
        let ha = self.up(h);
        let (mut mixed, mut coeff) = (self.zeros(self.cfg.hidden), self.zeros(self.cfg.hc_count));
        let g = self.hyper_geometry();
        let weights = LowRankHyperWeights {
            norm: v(&self.cache[&names[0]]),
            down: v(&self.cache[&names[1]]),
            down_scale: None,
            up: v(&self.cache[&names[2]]),
            up_scale: None,
        };
        if inject {
            let site = HyperInject {
                weights: v(&self.cache[&inj]),
                output: vm(&mut coeff),
            };
            ok(self
                .b
                .execute_low_rank_hyper_mix(v(&ha), weights, Some(site), g, vm(&mut mixed)));
        } else {
            ok(self
                .b
                .execute_low_rank_hyper_mix(v(&ha), weights, None, g, vm(&mut mixed)));
        }
        let (m, c) = (self.cfg.hidden, self.cfg.hc_count);
        (
            self.read(&mixed, m),
            if inject {
                self.read(&coeff, c)
            } else {
                Vec::new()
            },
        )
    }
    fn combine(&mut self, h: &[f32], block: &[f32], inject: &[f32]) -> Vec<f32> {
        let (ha, ba, ia) = (self.up(h), self.up(block), self.up(inject));
        let mut out = self.zeros(h.len());
        let g = self.hyper_geometry();
        ok(self
            .b
            .execute_low_rank_hyper_combine(v(&ha), v(&ba), v(&ia), g, vm(&mut out)));
        self.read(&out, h.len())
    }
}

struct Layer {
    gdn: Option<(Alloc, Alloc)>,
    kv: Option<(Alloc, Alloc)>,
    ple_ids: Vec<u32>,
    history: Option<Alloc>,
}

fn mixer(c: &mut Ctx, l: usize, st: &mut Layer, step: usize, x: &[f32]) -> Vec<f32> {
    let p = format!("{PREFIX}layers.{l}.");
    let cfg = c.cfg.clone();
    let hidden = cfg.hidden;
    if let Some((conv_state, recurrent)) = st.gdn.as_mut() {
        let (qd, vd) = (
            2 * cfg.gdn_key_heads * cfg.gdn_key_dim,
            cfg.gdn_value_heads * cfg.gdn_value_dim,
        );
        let names = ["a_log_placeholder"; 0];
        let _ = names;
        let qkv = c.lin(
            &format!("{p}linear_attn.in_proj_qkv.weight"),
            x,
            qd + vd,
            hidden,
        );
        let z = c.lin(&format!("{p}linear_attn.in_proj_z.weight"), x, vd, hidden);
        let b = c.lin(
            &format!("{p}linear_attn.in_proj_b.weight"),
            x,
            cfg.gdn_value_heads,
            hidden,
        );
        let a = c.lin(
            &format!("{p}linear_attn.in_proj_a.weight"),
            x,
            cfg.gdn_value_heads,
            hidden,
        );
        for n in ["conv1d.weight", "A_log", "dt_bias", "norm.weight"] {
            c.ensure(&format!("{p}linear_attn.{n}"));
        }
        let ins = [c.up(&qkv), c.up(&z), c.up(&b), c.up(&a)];
        let mut gated = c.zeros(vd);
        let g = ok(GatedDeltaNetGeometry::new(
            cfg.gdn_key_heads as u64,
            cfg.gdn_value_heads as u64,
            cfg.gdn_key_dim as u64,
            cfg.gdn_value_dim as u64,
            cfg.gdn_conv_kernel as u64,
            1e-6,
            cfg.eps,
            P,
            StoredDType::Bf16,
        ));
        let w = |n: &str| v(&c.cache[&format!("{p}linear_attn.{n}")]);
        ok(c.b.execute_gated_delta_net(
            GatedDeltaNetInputs {
                qkv: v(&ins[0]),
                z: v(&ins[1]),
                beta: v(&ins[2]),
                alpha: v(&ins[3]),
            },
            GatedDeltaNetWeights {
                conv: w("conv1d.weight"),
                a_log: w("A_log"),
                dt_bias: w("dt_bias"),
                norm: w("norm.weight"),
            },
            g,
            GatedDeltaNetState {
                conv: vm(conv_state),
                recurrent: vm(recurrent),
            },
            vm(&mut gated),
        ));
        let heads = c.read(&gated, vd);
        return c.lin(
            &format!("{p}linear_attn.out_proj.weight"),
            &heads,
            hidden,
            vd,
        );
    }
    let (keys, values) = st.kv.as_mut().expect("attention state");
    let (qw, kw) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
    let qg = c.lin(&format!("{p}self_attn.q_proj.weight"), x, 2 * qw, hidden);
    let k = c.lin(&format!("{p}self_attn.k_proj.weight"), x, kw, hidden);
    let val = c.lin(&format!("{p}self_attn.v_proj.weight"), x, kw, hidden);
    c.ensure(&format!("{p}self_attn.q_norm.weight"));
    c.ensure(&format!("{p}self_attn.k_norm.weight"));
    let ins = [c.up(&qg), c.up(&k), c.up(&val)];
    let mut out = c.zeros(qw);
    let g = ok(GroupedAttentionGeometry::new(
        cfg.heads as u64,
        cfg.kv_heads as u64,
        cfg.head_dim as u64,
        cfg.rotary_dim as u64,
        cfg.eps,
        cfg.rope_theta,
        64,
        P,
        StoredDType::Bf16,
    ));
    ok(c.b.execute_grouped_attention(
        GroupedAttentionInputs {
            gated_query: v(&ins[0]),
            key: v(&ins[1]),
            value: v(&ins[2]),
        },
        GroupedAttentionNorms {
            query: v(&c.cache[&format!("{p}self_attn.q_norm.weight")]),
            key: v(&c.cache[&format!("{p}self_attn.k_norm.weight")]),
        },
        g,
        step as u64,
        GroupedAttentionCache {
            keys: vm(keys),
            values: vm(values),
        },
        vm(&mut out),
    ));
    let heads = c.read(&out, qw);
    c.lin(&format!("{p}self_attn.o_proj.weight"), &heads, hidden, qw)
}

fn ple(c: &mut Ctx, l: usize, st: &mut Layer, token: u32, h: &[f32]) -> Vec<f32> {
    let cfg = c.cfg.clone();
    let idx = cfg
        .ple_layers
        .iter()
        .position(|x| *x == l)
        .expect("ple layer");
    let hash = atlas_oracle::qwen4::ple_hash::PleHash::new(&cfg, idx);
    st.ple_ids.push(token);
    let tables = NgramHashTables {
        multipliers: &hash.multipliers,
        head_sizes: &hash.head_sizes,
        head_offsets: &hash.head_offsets,
        ngram_size: cfg.ngram_size,
        eos_token: cfg.eos,
    };
    let rows: Vec<usize> = ok(ngram_row_indices(tables, &st.ple_ids))
        .iter()
        .map(|r| *r as usize)
        .collect();
    let table = read_ple_rows(&c.ck, &cfg, l, &rows).expect("ple rows");
    let p = format!("{PREFIX}layers.{l}.ple.");
    for n in [
        "key_proj",
        "value_proj",
        "norm_key",
        "norm_query",
        "norm_conv",
        "conv1d",
    ] {
        c.ensure(&format!("{p}{n}.weight"));
    }
    let (ha, ra) = (c.up(h), c.up(&table));
    let width = cfg.stream_width();
    let mut out = c.zeros(width);
    let g = ok(NgramEmbeddingGeometry::new(
        cfg.hc_count as u64,
        cfg.hidden as u64,
        cfg.ple_embed_dim as u64,
        cfg.ple_conv_kernel as u64,
        cfg.ngram_size as u64,
        cfg.eps,
        P,
        StoredDType::Bf16,
    ));
    let w = |n: &str| v(&c.cache[&format!("{p}{n}.weight")]);
    let weights = NgramEmbeddingWeights {
        key: w("key_proj"),
        key_scale: None,
        value: w("value_proj"),
        value_scale: None,
        norm_key: w("norm_key"),
        norm_query: w("norm_query"),
        norm_conv: w("norm_conv"),
        conv: w("conv1d"),
    };
    let history = st.history.as_mut().expect("history");
    ok(c.b.execute_ngram_embedding(v(&ha), v(&ra), weights, g, vm(history), vm(&mut out)));
    c.read(&out, width)
}

struct Moe {
    logits: Vec<f32>,
    ids: Vec<usize>,
    weights: Vec<f32>,
    out: Vec<f32>,
}

fn moe(c: &mut Ctx, l: usize, x: &[f32]) -> Moe {
    let cfg = c.cfg.clone();
    let p = format!("{PREFIX}layers.{l}.mlp.");
    let (hidden, inter) = (cfg.hidden, cfg.moe_inter);
    let logits = c.lin(&format!("{p}gate.weight"), x, cfg.experts, hidden);
    let (ids, weights) = route(
        &logits,
        cfg.experts_per_token,
        cfg.norm_topk,
        Precision::Bf16,
    );
    let mut order: Vec<usize> = (0..ids.len()).collect();
    order.sort_by_key(|i| ids[*i]);
    let mut acc = c.zeros(hidden);
    let (gate_up, down) = (
        format!("{p}experts.gate_up_proj"),
        format!("{p}experts.down_proj"),
    );
    for i in order {
        let e = ids[i];
        let gu_len = 2 * inter * hidden * 2;
        let gu = allocation(
            &mut c.b,
            &c.ck
                .read(&gate_up, (e * gu_len) as u64, gu_len)
                .expect("gate_up"),
        );
        let dn_len = hidden * inter * 2;
        let dn = allocation(
            &mut c.b,
            &c.ck.read(&down, (e * dn_len) as u64, dn_len).expect("down"),
        );
        let g = c.lin_alloc(&gu, 0, x, inter, hidden);
        let u = c.lin_alloc(&gu, inter, x, inter, hidden);
        let act = glu(c, &g, &u);
        let contribution = c.lin_alloc(&dn, 0, &act, hidden, inter);
        let ca = c.up(&contribution);
        ok(c.b.execute_rounded_weighted_accumulate(
            v(&ca),
            weights[i],
            hidden as u64,
            P,
            vm(&mut acc),
        ));
    }
    let s = |n: &str| format!("{p}shared_expert.{n}.weight");
    let sg = c.lin(&s("gate_proj"), x, cfg.shared_inter, hidden);
    let su = c.lin(&s("up_proj"), x, cfg.shared_inter, hidden);
    let act = glu(c, &sg, &su);
    let shared = c.lin(&s("down_proj"), &act, hidden, cfg.shared_inter);
    let logit = c.lin(&format!("{p}shared_expert_gate.weight"), x, 1, hidden);
    let (sa, la) = (c.up(&shared), c.up(&logit));
    let mut out = c.zeros(hidden);
    ok(c.b.execute_rounded_gated_add(v(&acc), v(&sa), v(&la), hidden as u64, P, vm(&mut out)));
    Moe {
        logits,
        ids,
        weights,
        out: c.read(&out, hidden),
    }
}

fn glu(c: &mut Ctx, g: &[f32], u: &[f32]) -> Vec<f32> {
    let (ga, ua) = (c.up(g), c.up(u));
    let mut out = c.zeros(g.len());
    ok(c.b.execute_rounded_glu(v(&ga), v(&ua), g.len() as u64, P, vm(&mut out)));
    c.read(&out, g.len())
}

fn root() -> PathBuf {
    match std::env::var("ATLAS_QWEN4_ROOT") {
        Ok(p) => PathBuf::from(p),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../../models/Qwen4-35B-A3B-OBLITERATED"),
    }
}

fn run_layer(layer: usize) {
    let root = root();
    let dumps = PathBuf::from(std::env::var("ATLAS_QWEN4_DUMPS").expect("ATLAS_QWEN4_DUMPS"))
        .join("raw-bf16");
    let model = Qwen4Model::open(&root, Precision::Bf16).expect("model");
    let cfg = model.config.clone();
    let mut c = Ctx {
        b: ReferenceDeviceMemory::new(),
        ck: Checkpoint::open(&root).expect("checkpoint"),
        cfg: cfg.clone(),
        cache: HashMap::new(),
    };
    let mut oracle = model.new_state();
    let width = cfg.stream_width();
    let mut st = Layer {
        gdn: None,
        kv: None,
        ple_ids: vec![cfg.eos; cfg.ngram_size - 1],
        history: None,
    };
    match cfg.layers[layer] {
        LayerKind::LinearAttention => {
            let conv = c.zeros(cfg.gdn_conv_dim() * (cfg.gdn_conv_kernel - 1));
            let rec = c.zeros(cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim);
            st.gdn = Some((conv, rec));
        }
        LayerKind::FullAttention => {
            let n = 64 * cfg.kv_heads * cfg.head_dim * P.stored_bytes() as usize;
            st.kv = Some((c.zero_bytes(n), c.zero_bytes(n)));
        }
    }
    if cfg.ple_layers.contains(&layer) {
        st.history = Some(c.zeros((cfg.ple_conv_kernel - 1) * cfg.ngram_size * width));
    }
    let mut worst: HashMap<String, f32> = HashMap::new();
    for step in 0..STEPS {
        let dir = dumps.join(format!("t{step:03}"));
        let meta = std::fs::read_to_string(dir.join("meta.json")).expect("meta");
        let token: u32 = meta
            .split("\"token\":")
            .nth(1)
            .expect("token")
            .trim()
            .split([',', '}'])
            .next()
            .expect("n")
            .trim()
            .parse()
            .expect("int");
        let numpy = |name: &str| read_npy(&dir.join(format!("{name}.npy")));
        let input = if layer == 0 {
            model.stream_bundle(&model.embedding(token).expect("embedding"))
        } else {
            numpy(&format!("L{:02}_stream_out", layer - 1))
                .into_iter()
                .collect()
        };
        let mut stages = Vec::new();
        let _ = model
            .layer_forward(&mut oracle, layer, token, &input, None, true, &mut stages)
            .expect("oracle");
        oracle.advance();
        let want = |n: &str| match stages
            .iter()
            .find(|(s, _)| *s == format!("L{layer:02}_{n}"))
            .map(|(_, d)| d)
        {
            Some(StageData::F32(x)) => x.clone(),
            Some(StageData::I32(x)) => x.iter().map(|i| *i as f32).collect(),
            None => panic!("missing oracle stage {n}"),
        };
        let mut check = |n: &str, ours: &[f32]| {
            assert_bits(ours, &want(n), &format!("step {step} {n}"));
            let reference = numpy(&format!("L{layer:02}_{n}"));
            let top = reference.iter().fold(0.0_f32, |m, y| m.max(y.abs()));
            let ulps = ours
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs() / bf16_ulp(top))
                .fold(0.0_f32, f32::max);
            let entry = worst.entry(n.to_owned()).or_insert(0.0);
            *entry = entry.max(ulps);
        };
        let mut h = input.clone();
        if cfg.ple_layers.contains(&layer) {
            let p = ple(&mut c, layer, &mut st, token, &h);
            check("ple", &p);
            let (ha, pa) = (c.up(&h), c.up(&p));
            let mut sum = c.zeros(width);
            ok(c.b.execute_rounded_add(v(&ha), v(&pa), width as u64, P, vm(&mut sum)));
            h = c.read(&sum, width);
        }
        let pre = format!("{PREFIX}layers.{layer}.");
        let (mixed, inject) = c.mix(&format!("{pre}attn_hyper_connection"), &h, true);
        check("attn_in", &mixed);
        let attn = mixer(&mut c, layer, &mut st, step, &mixed);
        check("attn_out", &attn);
        h = c.combine(&h, &attn, &inject);
        let (mixed, inject) = c.mix(&format!("{pre}mlp_hyper_connection"), &h, true);
        check("mlp_in", &mixed);
        let m = moe(&mut c, layer, &mixed);
        check("router_logits", &m.logits);
        check(
            "router_ids",
            &m.ids.iter().map(|i| *i as f32).collect::<Vec<_>>(),
        );
        check("router_weights", &m.weights);
        check("moe_out", &m.out);
        h = c.combine(&h, &m.out, &inject);
        check("stream_out", &h);
    }
    let mut names: Vec<_> = worst.into_iter().collect();
    names.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, ulps) in names {
        println!("layer {layer} {name}: max tensor ulps vs numpy {ulps:.2}");
    }
}

#[test]
#[ignore = "needs the Qwen4 checkpoint and numpy dumps"]
fn qwen4_gdn_layer_0_matches_oracle_bit_exact() {
    run_layer(0);
}

#[test]
#[ignore = "needs the Qwen4 checkpoint and numpy dumps"]
fn qwen4_gdn_ngram_layer_1_matches_oracle_bit_exact() {
    run_layer(1);
}

#[test]
#[ignore = "needs the Qwen4 checkpoint and numpy dumps"]
fn qwen4_attention_layer_3_matches_oracle_bit_exact() {
    run_layer(3);
}
