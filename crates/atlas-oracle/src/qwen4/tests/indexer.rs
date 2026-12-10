use super::tiny_config;
use crate::qwen4::attention::{AttentionWeights, KvCache, attention_step, attention_step_keys};
use crate::qwen4::config::{IndexerConfig, Qwen4Config};
use crate::qwen4::indexer::{
    IndexerState, IndexerWeights, group_scores, indexer_step, select_groups,
};
use crate::qwen4::math::{Mat, Precision, Summation};
use crate::qwen4::norms::rms_norm;
use crate::qwen4::rope::{apply_rope, cos_sin, inv_freqs};

const ICFG: IndexerConfig = IndexerConfig {
    heads: 2,
    head_dim: 4,
    ratio: 2,
    budget: 4,
};

fn pseudo(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn weights(cfg: &Qwen4Config) -> IndexerWeights {
    let rows = (ICFG.heads + 1) * ICFG.head_dim;
    IndexerWeights {
        qk_proj: Mat::from_f32(rows, cfg.hidden, &pseudo(rows * cfg.hidden, 7)),
        q_norm: pseudo(ICFG.head_dim, 8),
        k_norm: pseudo(ICFG.head_dim, 9),
    }
}

fn from_scratch(
    cfg: &Qwen4Config,
    w: &IndexerWeights,
    xs: &[Vec<f32>],
    mode: Precision,
) -> Vec<usize> {
    let (nh, hd, ratio) = (ICFG.heads, ICFG.head_dim, ICFG.ratio);
    let order = Summation::Sequential;
    let qk: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| w.qk_proj.linear(x, mode, order))
        .collect();
    let inv = inv_freqs(cfg.rope_theta, cfg.rotary_dim);
    let c = xs.len();
    let mut pooled = Vec::new();
    for g in 0..c / ratio {
        let mean: Vec<f32> = (0..hd)
            .map(|j| {
                let mut acc = 0.0_f32;
                for row in &qk[g * ratio..(g + 1) * ratio] {
                    acc += row[nh * hd + j];
                }
                mode.r(acc / ratio as f32)
            })
            .collect();
        let mut key = rms_norm(&mean, &w.k_norm, hd, cfg.eps, mode);
        let (cos, sin) = cos_sin(&inv, g * ratio, mode);
        apply_rope(&mut key, &cos, &sin, mode);
        pooled.extend(key);
    }
    let q_norm: Vec<f32> = w.q_norm.iter().cycle().take(nh * hd).copied().collect();
    let mut q = rms_norm(&qk[c - 1][..nh * hd], &q_norm, hd, cfg.eps, mode);
    let (cos, sin) = cos_sin(&inv, c - 1, mode);
    for head in q.chunks_mut(hd) {
        apply_rope(head, &cos, &sin, mode);
    }
    let complete = c / ratio;
    if complete <= ICFG.group_budget() {
        return (0..c).collect();
    }
    let groups = select_groups(&group_scores(&q, &pooled, hd), ICFG.group_budget());
    let mut visible: Vec<usize> = groups
        .iter()
        .flat_map(|g| g * ratio..(g + 1) * ratio)
        .collect();
    visible.extend(complete * ratio..c);
    visible
}

#[test]
fn ties_prefer_the_lower_group_and_come_back_ascending() {
    assert_eq!(select_groups(&[1.0, 3.0, 3.0, 2.0, 3.0], 2), vec![1, 2]);
    assert_eq!(select_groups(&[0.0, -0.0, 5.0, 0.0], 2), vec![0, 2]);
    assert_eq!(select_groups(&[-0.0, 0.0, 0.0], 2), vec![0, 1]);
    assert_eq!(select_groups(&[0.5, 0.25, 4.0, 1.0], 3), vec![0, 2, 3]);
}

#[test]
fn scores_sum_relu_heads_and_scale() {
    let q = [1.0, 0.0, 0.0, 0.0, -1.0, 2.0, 0.0, 0.0];
    let pooled = [2.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0];
    assert_eq!(group_scores(&q, &pooled, 4), vec![1.0, 0.0]);
}

#[test]
fn decode_state_matches_recomputation_and_limits_from_the_budget() {
    let cfg = tiny_config(&|_| {});
    let w = weights(&cfg);
    for mode in [Precision::F32, Precision::Bf16] {
        let mut st = IndexerState::default();
        let mut xs = Vec::new();
        for pos in 0..21 {
            let x = pseudo(cfg.hidden, 100 + pos as u32);
            xs.push(x.clone());
            let got = indexer_step(
                &cfg,
                &ICFG,
                &w,
                &mut st,
                &x,
                pos,
                mode,
                Summation::Sequential,
            );
            let c = pos + 1;
            let complete = c / ICFG.ratio;
            assert_eq!(st.complete_groups(ICFG.head_dim), complete);
            let expect = from_scratch(&cfg, &w, &xs, mode);
            match got {
                None => {
                    assert!(complete <= ICFG.group_budget(), "{pos}");
                    assert_eq!(expect, (0..c).collect::<Vec<_>>());
                    assert!(st.last.is_none());
                }
                Some(visible) => {
                    assert!(complete > ICFG.group_budget(), "{pos}");
                    assert_eq!(visible, expect, "{pos} {mode:?}");
                    let tail = c % ICFG.ratio;
                    assert_eq!(visible.len(), ICFG.budget + tail);
                    assert_eq!(
                        visible.contains(&pos),
                        tail > 0
                            || st
                                .last
                                .as_ref()
                                .unwrap()
                                .groups
                                .contains(&(pos / ICFG.ratio))
                    );
                    assert!(visible.windows(2).all(|p| p[0] < p[1]));
                }
            }
        }
        assert!(st.last.is_some());
    }
}

#[test]
fn attention_over_every_key_equals_the_plain_step() {
    let cfg = tiny_config(&|_| {});
    let (h, nh, nkv, hd) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim);
    let m =
        |rows: usize, cols: usize, seed: u32| Mat::from_f32(rows, cols, &pseudo(rows * cols, seed));
    let w = AttentionWeights {
        q_proj: m(nh * hd * 2, h, 1),
        k_proj: m(nkv * hd, h, 2),
        v_proj: m(nkv * hd, h, 3),
        o_proj: m(h, nh * hd, 4),
        q_norm: pseudo(hd, 5),
        k_norm: pseudo(hd, 6),
    };
    let (mut a, mut b, mut c) = (KvCache::default(), KvCache::default(), KvCache::default());
    for pos in 0..6 {
        let x = pseudo(h, 50 + pos as u32);
        let (mode, order) = (Precision::Bf16, Summation::Sequential);
        let plain = attention_step(&cfg, &w, &mut a, &x, pos, mode, order);
        let all: Vec<usize> = (0..=pos).collect();
        let keyed = attention_step_keys(&cfg, &w, &mut b, &x, pos, Some(&all), mode, order);
        assert_eq!(plain, keyed);
        let some: Vec<usize> = (0..=pos).filter(|t| t % 2 == pos % 2).collect();
        let fewer = attention_step_keys(&cfg, &w, &mut c, &x, pos, Some(&some), mode, order);
        if some.len() < all.len() {
            assert_ne!(plain, fewer, "{pos}");
        }
    }
}
