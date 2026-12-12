use atlas_backend::{HyperInject, LowRankHyperGeometry, LowRankHyperWeights, ModelBackend};
use atlas_core::{LowRankHyperConnectionPlan, StoredDType, TensorRole, WeightGroupId};

use super::{Kernels, Site, keep, step, undo, undo_bk, view, view_mut};
use crate::RuntimeError;

/// What `combine_mix` made: the new bundle, the mixed sublayer input and the inject coefficients.
pub(in crate::runtime::qwen4) struct CombinedMix<A> {
    pub(in crate::runtime::qwen4) combined: A,
    pub(in crate::runtime::qwen4) mixed: A,
    pub(in crate::runtime::qwen4) inject: Option<A>,
}

impl<B: ModelBackend> Kernels<'_, B> {
    pub(in crate::runtime::qwen4) fn hyper_geometry(
        &self,
        p: LowRankHyperConnectionPlan,
        dtype: StoredDType,
    ) -> Result<LowRankHyperGeometry, RuntimeError> {
        match LowRankHyperGeometry::new(
            u64::from(p.streams()),
            p.hidden(),
            p.rank(),
            p.norm_eps(),
            self.precision,
            dtype,
        ) {
            Ok(g) => Ok(g),
            Err(e) => Err(Site::Stream.err(self.op, e)),
        }
    }

    /// Mixed sublayer input and, with inject, the per-stream coefficients.
    pub(in crate::runtime::qwen4) fn mix(
        &mut self,
        group: WeightGroupId,
        p: LowRankHyperConnectionPlan,
        streams: &B::Allocation,
    ) -> Result<(B::Allocation, Option<B::Allocation>), RuntimeError> {
        let norm = step!(self.weight(group, TensorRole::HyperConnectionNormalization));
        let down = step!(self.weight(group, TensorRole::HyperConnectionDownWeight));
        let up = step!(self.weight(group, TensorRole::HyperConnectionUpWeight));
        let g = step!(self.hyper_geometry(p, norm.dtype));
        let mut mixed = step!(self.take(Site::Stream, p.hidden() * 4));
        // The injection coefficients, when present, are the only held buffer.
        let mut held = Vec::new();
        if p.has_inject() {
            keep!(
                self,
                held + mixed,
                self.take(Site::Stream, u64::from(p.streams()) * 4)
            );
        }
        let sv = undo!(self, held + mixed, view(Site::Stream, self.op, streams));
        let inject = match held.last_mut() {
            Some(c) => {
                let w = undo!(
                    self,
                    held + mixed,
                    self.weight(group, TensorRole::HyperConnectionInjectWeight)
                );
                Some(HyperInject {
                    weights: w.view,
                    output: undo!(self, held + mixed, view_mut(Site::Stream, self.op, c)),
                })
            }
            None => None,
        };
        let weights = LowRankHyperWeights {
            norm: norm.view,
            down: down.view,
            down_scale: down.scales,
            up: up.view,
            up_scale: up.scales,
        };
        let mv = undo!(
            self,
            held + mixed,
            view_mut(Site::Stream, self.op, &mut mixed)
        );
        undo_bk!(
            self,
            held + mixed,
            Site::Stream,
            self.memory
                .execute_low_rank_hyper_mix(sv, weights, inject, g, mv)
        );
        Ok((mixed, held.pop()))
    }

    /// `combine` of one site (its plan and norm dtype) into a new bundle, then `mix` of that bundle.
    pub(in crate::runtime::qwen4) fn combine_mix(
        &mut self,
        group: WeightGroupId,
        (combine_plan, combine_dtype): (LowRankHyperConnectionPlan, StoredDType),
        p: LowRankHyperConnectionPlan,
        streams: &B::Allocation,
        block: &B::Allocation,
        block_inject: &B::Allocation,
    ) -> Result<CombinedMix<B::Allocation>, RuntimeError> {
        let norm = step!(self.weight(group, TensorRole::HyperConnectionNormalization));
        let down = step!(self.weight(group, TensorRole::HyperConnectionDownWeight));
        let up = step!(self.weight(group, TensorRole::HyperConnectionUpWeight));
        let combine_geometry = step!(self.hyper_geometry(combine_plan, combine_dtype));
        let g = step!(self.hyper_geometry(p, norm.dtype));
        let mut combined = step!(self.take(Site::Stream, combine_plan.stream_features() * 4));
        let mut held = Vec::new();
        let mut mixed = undo!(
            self,
            held + combined,
            self.take(Site::Stream, p.hidden() * 4)
        );
        if p.has_inject() {
            keep!(
                self,
                held + combined + mixed,
                self.take(Site::Stream, u64::from(p.streams()) * 4)
            );
        }
        let sv = undo!(
            self,
            held + combined + mixed,
            view(Site::Stream, self.op, streams)
        );
        let bv = undo!(
            self,
            held + combined + mixed,
            view(Site::Stream, self.op, block)
        );
        let iv = undo!(
            self,
            held + combined + mixed,
            view(Site::Stream, self.op, block_inject)
        );
        let inject = match held.last_mut() {
            Some(c) => {
                let w = undo!(
                    self,
                    held + combined + mixed,
                    self.weight(group, TensorRole::HyperConnectionInjectWeight)
                );
                Some(HyperInject {
                    weights: w.view,
                    output: undo!(
                        self,
                        held + combined + mixed,
                        view_mut(Site::Stream, self.op, c)
                    ),
                })
            }
            None => None,
        };
        let weights = LowRankHyperWeights {
            norm: norm.view,
            down: down.view,
            down_scale: down.scales,
            up: up.view,
            up_scale: up.scales,
        };
        let cv = undo!(
            self,
            held + combined + mixed,
            view_mut(Site::Stream, self.op, &mut combined)
        );
        let mv = undo!(
            self,
            held + combined + mixed,
            view_mut(Site::Stream, self.op, &mut mixed)
        );
        undo_bk!(
            self,
            held + combined + mixed,
            Site::Stream,
            self.memory.execute_low_rank_hyper_combine_mix(
                sv,
                bv,
                iv,
                combine_geometry,
                cv,
                weights,
                inject,
                g,
                mv
            )
        );
        Ok(CombinedMix {
            combined,
            mixed,
            inject: held.pop(),
        })
    }

    pub(in crate::runtime::qwen4) fn collapse(
        &mut self,
        group: WeightGroupId,
        p: LowRankHyperConnectionPlan,
        streams: &B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let norm = step!(self.weight(group, TensorRole::HyperConnectionNormalization));
        let down = step!(self.weight(group, TensorRole::HyperConnectionDownWeight));
        let up = step!(self.weight(group, TensorRole::HyperConnectionUpWeight));
        let g = step!(self.hyper_geometry(p, norm.dtype));
        let mut mixed = step!(self.take(Site::Stream, p.hidden() * 4));
        let mut held = Vec::new();
        let sv = undo!(self, held + mixed, view(Site::Stream, self.op, streams));
        let weights = LowRankHyperWeights {
            norm: norm.view,
            down: down.view,
            down_scale: down.scales,
            up: up.view,
            up_scale: up.scales,
        };
        let mv = undo!(
            self,
            held + mixed,
            view_mut(Site::Stream, self.op, &mut mixed)
        );
        undo_bk!(
            self,
            held + mixed,
            Site::Stream,
            self.memory
                .execute_low_rank_hyper_collapse(sv, weights, g, mv)
        );
        Ok(mixed)
    }

    pub(in crate::runtime::qwen4) fn combine(
        &mut self,
        p: LowRankHyperConnectionPlan,
        dtype: StoredDType,
        streams: &B::Allocation,
        block: &B::Allocation,
        inject: &B::Allocation,
    ) -> Result<B::Allocation, RuntimeError> {
        let g = step!(self.hyper_geometry(p, dtype));
        let mut out = step!(self.take(Site::Stream, p.stream_features() * 4));
        let mut held = Vec::new();
        let sv = undo!(self, held + out, view(Site::Stream, self.op, streams));
        let bv = undo!(self, held + out, view(Site::Stream, self.op, block));
        let iv = undo!(self, held + out, view(Site::Stream, self.op, inject));
        let ov = undo!(self, held + out, view_mut(Site::Stream, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Stream,
            self.memory
                .execute_low_rank_hyper_combine(sv, bv, iv, g, ov)
        );
        Ok(out)
    }
}
