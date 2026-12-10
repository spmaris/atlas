use atlas_backend::{
    DeviceAllocationViewMut, GatedDeltaNetGeometry, GatedDeltaNetInputs, GatedDeltaNetState,
    GatedDeltaNetWeights, GroupedAttentionCache, GroupedAttentionGeometry, GroupedAttentionInputs,
    GroupedAttentionNorms, GroupedAttentionSelection, ModelBackend,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, TokenMixPlan, WeightGroupId};

use super::kernels::{Kernels, Site, step, undo, undo_bk, view, view_mut};
use crate::RuntimeError;

impl<B: ModelBackend> Kernels<'_, B> {
    /// Gated delta-net mixer: input projections, the recurrent kernel and the
    /// output projection. `conv` and `recurrent` advance by one token.
    pub(super) fn token_mix(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        x: &B::Allocation,
        conv: &mut B::Allocation,
        recurrent: &mut B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let hidden = plan.hidden_size();
        let (qkv_width, value_width) = (plan.qkv_width(), plan.value_width());
        let heads = u64::from(plan.value_heads());
        let qkv = step!(self.weight(group, TensorRole::LinearAttentionQkvWeight));
        let z = step!(self.weight(group, TensorRole::LinearAttentionGateWeight));
        let beta = step!(self.weight(group, TensorRole::LinearAttentionBetaWeight));
        let alpha = step!(self.weight(group, TensorRole::LinearAttentionDecayInputWeight));
        // Held temporaries: qkv, z, beta, alpha, then the gated output.
        let mut held = step!(self.lin_group(
            x,
            &[
                (&qkv, qkv_width),
                (&z, value_width),
                (&beta, heads),
                (&alpha, heads)
            ],
            hidden
        ));
        let conv_weight = undo!(
            self,
            held,
            self.weight(group, TensorRole::LinearAttentionConvWeight)
        );
        let a_log = undo!(
            self,
            held,
            self.weight(group, TensorRole::LinearAttentionDecayLog)
        );
        let dt_bias = undo!(
            self,
            held,
            self.weight(group, TensorRole::LinearAttentionDecayBias)
        );
        let norm = undo!(
            self,
            held,
            self.weight(group, TensorRole::LinearAttentionOutputNormalization)
        );
        let geometry = undo_bk!(
            self,
            held,
            Site::Attention,
            GatedDeltaNetGeometry::new(
                u64::from(plan.key_heads()),
                heads,
                u64::from(plan.key_dim()),
                u64::from(plan.value_dim()),
                u64::from(plan.conv_kernel()),
                plan.l2_eps(),
                plan.norm_eps(),
                self.precision,
                conv_weight.dtype,
            )
        );
        let mut gated = undo!(self, held, self.take(Site::Attention, value_width * 4));
        let inputs = GatedDeltaNetInputs {
            qkv: undo!(self, held + gated, view(Site::Attention, self.op, &held[0])),
            z: undo!(self, held + gated, view(Site::Attention, self.op, &held[1])),
            beta: undo!(self, held + gated, view(Site::Attention, self.op, &held[2])),
            alpha: undo!(self, held + gated, view(Site::Attention, self.op, &held[3])),
        };
        let weights = GatedDeltaNetWeights {
            conv: conv_weight.view,
            a_log: a_log.view,
            dt_bias: dt_bias.view,
            norm: norm.view,
        };
        let state = GatedDeltaNetState {
            conv: undo!(self, held + gated, view_mut(Site::Attention, self.op, conv)),
            recurrent: undo!(
                self,
                held + gated,
                view_mut(Site::Attention, self.op, recurrent)
            ),
        };
        let output = undo!(
            self,
            held + gated,
            view_mut(Site::Attention, self.op, &mut gated)
        );
        undo_bk!(
            self,
            held + gated,
            Site::Attention,
            self.memory
                .execute_gated_delta_net(inputs, weights, geometry, state, output)
        );
        self.recycle(&mut held);
        let w = undo!(
            self,
            held + gated,
            self.weight(group, TensorRole::LinearAttentionOutputWeight)
        );
        let out = undo!(
            self,
            held + gated,
            self.lin(&gated, &w, 0, hidden, value_width)
        );
        self.put(gated);
        Ok(out)
    }

    /// Grouped-query attention for the token at `position`; appends its key and
    /// value to the caches of `capacity` positions.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call is the plan, its weights, the input and the cache state"
    )]
    pub(super) fn attention(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        x: &B::Allocation,
        keys: &mut B::Allocation,
        values: &mut B::Allocation,
        index: &mut [B::Allocation],
        capacity: u64,
        position: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        let selected = match plan.indexer() {
            Some(_) => step!(self.index_keys(group, plan, x, index, capacity, position)),
            None => None,
        };
        let mut held = Vec::new();
        let selected = match selected {
            Some(s) => {
                let parts = (s.count, s.ratio, s.tail_start);
                held.push(s.groups);
                Some(parts)
            }
            None => None,
        };
        let hidden = plan.hidden_size();
        let head_dim = u64::from(plan.head_dim());
        let query_width = u64::from(plan.heads()) * head_dim;
        let kv_width = u64::from(plan.kv_heads()) * head_dim;
        let query = step!(self.weight(group, TensorRole::AttentionGatedQueryWeight));
        let key = step!(self.weight(group, TensorRole::AttentionKeyWeight));
        let value = step!(self.weight(group, TensorRole::AttentionValueWeight));
        let mut projected = undo!(
            self,
            held,
            self.lin_group(
                x,
                &[
                    (&query, 2 * query_width),
                    (&key, kv_width),
                    (&value, kv_width)
                ],
                hidden
            )
        );
        projected.append(&mut held);
        let mut held = projected;
        let query_norm = undo!(
            self,
            held,
            self.weight(group, TensorRole::AttentionQueryHeadNormalization)
        );
        let key_norm = undo!(
            self,
            held,
            self.weight(group, TensorRole::AttentionKeyHeadNormalization)
        );
        let geometry = undo_bk!(
            self,
            held,
            Site::Attention,
            GroupedAttentionGeometry::new(
                u64::from(plan.heads()),
                u64::from(plan.kv_heads()),
                head_dim,
                u64::from(plan.rotary_dim()),
                plan.epsilon(),
                plan.rope_base(),
                capacity,
                self.precision,
                query_norm.dtype,
            )
        );
        let mut out = undo!(self, held, self.take(Site::Attention, query_width * 4));
        let inputs = GroupedAttentionInputs {
            gated_query: undo!(self, held + out, view(Site::Attention, self.op, &held[0])),
            key: undo!(self, held + out, view(Site::Attention, self.op, &held[1])),
            value: undo!(self, held + out, view(Site::Attention, self.op, &held[2])),
        };
        let norms = GroupedAttentionNorms {
            query: query_norm.view,
            key: key_norm.view,
        };
        let cache = GroupedAttentionCache {
            keys: undo!(self, held + out, view_mut(Site::Attention, self.op, keys)),
            values: undo!(self, held + out, view_mut(Site::Attention, self.op, values)),
        };
        let output: DeviceAllocationViewMut<'_, B::Allocation> = undo!(
            self,
            held + out,
            view_mut(Site::Attention, self.op, &mut out)
        );
        let run = match selected {
            Some((count, ratio, tail_start)) => match view(Site::Attention, self.op, &held[3]) {
                Ok(groups) => {
                    let selection = GroupedAttentionSelection {
                        groups,
                        count,
                        ratio,
                        tail_start,
                    };
                    self.memory.execute_grouped_attention_selected(
                        inputs, norms, geometry, position, selection, cache, output,
                    )
                }
                Err(e) => {
                    held.push(out);
                    self.recycle(&mut held);
                    return Err(e);
                }
            },
            None => self
                .memory
                .execute_grouped_attention(inputs, norms, geometry, position, cache, output),
        };
        undo_bk!(self, held + out, Site::Attention, run);
        self.recycle(&mut held);
        let w = undo!(
            self,
            held + out,
            self.weight(group, TensorRole::AttentionOutputWeight)
        );
        let projected = undo!(self, held + out, self.lin(&out, &w, 0, hidden, query_width));
        self.put(out);
        Ok(projected)
    }
}
