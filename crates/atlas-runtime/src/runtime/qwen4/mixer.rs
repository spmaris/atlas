use atlas_backend::{
    DeviceAllocationViewMut, GatedDeltaNetGeometry, GatedDeltaNetInputs, GatedDeltaNetState,
    GatedDeltaNetWeights, GroupedAttentionCache, GroupedAttentionGeometry, GroupedAttentionInputs,
    GroupedAttentionNorms, GroupedAttentionSelection, ModelBackend,
};
use atlas_core::{GroupedAttentionPlan, TensorRole, TokenMixPlan, WeightGroupId};

use super::host_rows::cache_view;
use super::kernels::{Kernels, Site, bk, step, undo, undo_bk, view, view_mut};
use super::linear_group::{Members, members};
use crate::RuntimeError;

impl<'a, B: ModelBackend> Kernels<'a, B> {
    /// The token mixer's input projections: qkv, z, beta and alpha with their widths.
    pub(super) fn token_mix_weights(
        &self,
        group: WeightGroupId,
        plan: TokenMixPlan,
    ) -> Result<Members<'a, B::Allocation, 4>, RuntimeError> {
        let heads = u64::from(plan.value_heads());
        Ok([
            (
                self.weight(group, TensorRole::LinearAttentionQkvWeight)?,
                plan.qkv_width(),
            ),
            (
                self.weight(group, TensorRole::LinearAttentionGateWeight)?,
                plan.value_width(),
            ),
            (
                self.weight(group, TensorRole::LinearAttentionBetaWeight)?,
                heads,
            ),
            (
                self.weight(group, TensorRole::LinearAttentionDecayInputWeight)?,
                heads,
            ),
        ])
    }

    /// The attention's input projections: gated query, key and value with their widths.
    pub(super) fn attention_weights(
        &self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
    ) -> Result<Members<'a, B::Allocation, 3>, RuntimeError> {
        let head_dim = u64::from(plan.head_dim());
        let query_width = u64::from(plan.heads()) * head_dim;
        let kv_width = u64::from(plan.kv_heads()) * head_dim;
        Ok([
            (
                self.weight(group, TensorRole::AttentionGatedQueryWeight)?,
                2 * query_width,
            ),
            (
                self.weight(group, TensorRole::AttentionKeyWeight)?,
                kv_width,
            ),
            (
                self.weight(group, TensorRole::AttentionValueWeight)?,
                kv_width,
            ),
        ])
    }

    /// The shared expert's input projections: gate, up and the shared gate logit.
    pub(super) fn shared_weights(
        &self,
        group: WeightGroupId,
    ) -> Result<(Members<'a, B::Allocation, 3>, u64), RuntimeError> {
        let gate_proj = self.weight(group, TensorRole::ExpertGateWeight)?;
        let (inter, hidden) = match gate_proj.shape {
            [inter, hidden] => (*inter, *hidden),
            _ => return Err(RuntimeError::ForwardContract),
        };
        Ok((
            [
                (gate_proj, inter),
                (self.weight(group, TensorRole::ExpertUpWeight)?, inter),
                (self.weight(group, TensorRole::SharedExpertGateWeight)?, 1),
            ],
            hidden,
        ))
    }
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// Gated delta-net mixer: input projections (unless `pre` holds them), the
    /// recurrent kernel and, unless `defer`, the output projection. `conv` and
    /// `recurrent` advance by one token.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call is the plan, its weights, the input and the recurrent state"
    )]
    pub(super) fn token_mix(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        x: &B::Allocation,
        pre: Vec<B::Allocation>,
        conv: &mut B::Allocation,
        recurrent: &mut B::Allocation,
        defer: bool,
    ) -> Result<B::Allocation, RuntimeError> {
        let hidden = plan.hidden_size();
        let value_width = plan.value_width();
        let heads = u64::from(plan.value_heads());
        // Held temporaries: qkv, z, beta, alpha, then the gated output.
        let mut held = if pre.is_empty() {
            let weights = step!(self.token_mix_weights(group, plan));
            step!(self.lin_group(x, &members(&weights), hidden))
        } else {
            pre
        };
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
        if defer {
            return Ok(gated);
        }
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
    /// value to the caches of `capacity` positions. `pre` and `defer` as for `token_mix`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the call is the plan, its weights, the input and the cache state"
    )]
    pub(super) fn attention(
        &mut self,
        group: WeightGroupId,
        plan: GroupedAttentionPlan,
        x: &B::Allocation,
        mut pre: Vec<B::Allocation>,
        keys: &mut B::Allocation,
        values: &mut B::Allocation,
        index: &mut [B::Allocation],
        capacity: u64,
        position: u64,
        defer: bool,
    ) -> Result<B::Allocation, RuntimeError> {
        let selected = match plan.indexer() {
            Some(_) => undo!(
                self,
                pre,
                self.index_keys(group, plan, x, index, capacity, position)
            ),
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
        let mut projected = if pre.is_empty() {
            let weights = undo!(self, held, self.attention_weights(group, plan));
            undo!(self, held, self.lin_group(x, &members(&weights), hidden))
        } else {
            pre
        };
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
            keys: undo!(self, held + out, cache_view(self.op, keys, &geometry)),
            values: undo!(self, held + out, cache_view(self.op, values, &geometry)),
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
        if defer {
            return Ok(out);
        }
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

impl<B: ModelBackend> Kernels<'_, B> {
    /// The gated delta-net recurrence of every row in order, in one backend
    /// call, from each row's precomputed input projections (qkv, z, beta,
    /// alpha); returns each row's gated output before the output projection.
    /// Unless `slots` is empty, the call also leaves the state after row `k`
    /// in `slots[k]` (`[conv, recurrent]`) for every row but the last.
    /// `pres` goes back to the pool on every path.
    pub(super) fn token_mix_rows(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        pres: Vec<Vec<B::Allocation>>,
        (conv, recurrent): (&mut B::Allocation, &mut B::Allocation),
        slots: &mut [Vec<B::Allocation>],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        self.token_mix_into(group, plan, pres, &mut [(conv, recurrent)], Some(slots))
    }

    /// One row of each of several streams through the recurrence in one
    /// backend call: row `n` advances `states[n]`. As for `token_mix_rows`.
    pub(super) fn token_mix_streams(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        pres: Vec<Vec<B::Allocation>>,
        states: &mut [(&mut B::Allocation, &mut B::Allocation)],
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        self.token_mix_into(group, plan, pres, states, None)
    }

    fn token_mix_into(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        mut pres: Vec<Vec<B::Allocation>>,
        states: &mut [(&mut B::Allocation, &mut B::Allocation)],
        slots: Option<&mut [Vec<B::Allocation>]>,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        let mut outs = Vec::with_capacity(pres.len());
        let result = self.token_mix_rows_into(group, plan, &pres, states, slots, &mut outs);
        for pre in &mut pres {
            self.recycle(pre);
        }
        match result {
            Ok(()) => Ok(outs),
            Err(error) => {
                self.recycle(&mut outs);
                Err(error)
            }
        }
    }

    fn token_mix_rows_into(
        &mut self,
        group: WeightGroupId,
        plan: TokenMixPlan,
        pres: &[Vec<B::Allocation>],
        states: &mut [(&mut B::Allocation, &mut B::Allocation)],
        slots: Option<&mut [Vec<B::Allocation>]>,
        outs: &mut Vec<B::Allocation>,
    ) -> Result<(), RuntimeError> {
        let conv_weight = self.weight(group, TensorRole::LinearAttentionConvWeight)?;
        let a_log = self.weight(group, TensorRole::LinearAttentionDecayLog)?;
        let dt_bias = self.weight(group, TensorRole::LinearAttentionDecayBias)?;
        let norm = self.weight(group, TensorRole::LinearAttentionOutputNormalization)?;
        let geometry = bk!(
            self,
            Site::Attention,
            GatedDeltaNetGeometry::new(
                u64::from(plan.key_heads()),
                u64::from(plan.value_heads()),
                u64::from(plan.key_dim()),
                u64::from(plan.value_dim()),
                u64::from(plan.conv_kernel()),
                plan.l2_eps(),
                plan.norm_eps(),
                self.precision,
                conv_weight.dtype,
            )
        );
        for _ in pres {
            outs.push(self.take(Site::Attention, plan.value_width() * 4)?);
        }
        let mut inputs = Vec::with_capacity(pres.len());
        for pre in pres {
            let [qkv, z, beta, alpha] = pre.as_slice() else {
                return Err(RuntimeError::ForwardContract);
            };
            inputs.push(GatedDeltaNetInputs {
                qkv: view(Site::Attention, self.op, qkv)?,
                z: view(Site::Attention, self.op, z)?,
                beta: view(Site::Attention, self.op, beta)?,
                alpha: view(Site::Attention, self.op, alpha)?,
            });
        }
        let weights = GatedDeltaNetWeights {
            conv: conv_weight.view,
            a_log: a_log.view,
            dt_bias: dt_bias.view,
            norm: norm.view,
        };
        let mut views_of_states = Vec::with_capacity(states.len());
        for (conv, recurrent) in states.iter_mut() {
            views_of_states.push(GatedDeltaNetState {
                conv: view_mut(Site::Attention, self.op, &mut **conv)?,
                recurrent: view_mut(Site::Attention, self.op, &mut **recurrent)?,
            });
        }
        let mut views = Vec::with_capacity(outs.len());
        for out in outs.iter_mut() {
            views.push(view_mut(Site::Attention, self.op, out)?);
        }
        // Row `k` of several snapshots into `slots[k]`; the last row needs none.
        let streams = slots.is_none();
        let mut snapshots = Vec::new();
        if let Some(slots) = slots.filter(|slots| !slots.is_empty() && inputs.len() > 1) {
            if slots.len() + 1 < inputs.len() {
                return Err(RuntimeError::ForwardContract);
            }
            for slot in slots.iter_mut().take(inputs.len() - 1) {
                let [conv, recurrent] = slot.as_mut_slice() else {
                    return Err(RuntimeError::ForwardContract);
                };
                snapshots.push(Some(GatedDeltaNetState {
                    conv: view_mut(Site::Attention, self.op, conv)?,
                    recurrent: view_mut(Site::Attention, self.op, recurrent)?,
                }));
            }
            snapshots.push(None);
        }
        let memory = &mut *self.memory;
        bk!(
            self,
            Site::Attention,
            match (streams, views_of_states.as_mut_slice()) {
                (true, states) => memory.execute_gated_delta_net_streams(
                    &inputs, &weights, geometry, states, &mut views
                ),
                (false, [state]) if snapshots.is_empty() => {
                    memory.execute_gated_delta_net_rows(
                        &inputs, &weights, geometry, state, &mut views,
                    )
                }
                (false, [state]) => memory.execute_gated_delta_net_rows_snapshots(
                    &inputs,
                    &weights,
                    geometry,
                    state,
                    &mut views,
                    &mut snapshots
                ),
                (false, _) => return Err(RuntimeError::ForwardContract),
            }
        );
        Ok(())
    }
}
