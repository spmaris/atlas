use super::{
    HashedRoutingPlan, Ranking, ScoredRoutingPlan, decision_from_ids, scores_from_logits,
    validate_evidence,
};
use crate::{RoutingDecision, RoutingError, TokenId, WeightGroupId};

impl RoutingDecision {
    /// Scored routing: ranks by `score + bias` (the bias is selection-only),
    /// then weights the *unbiased* scores of the selected experts.
    pub fn from_scored(
        plan: &ScoredRoutingPlan,
        logits: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Self, RoutingError> {
        let scores = match scores_from_logits(plan.score, logits, plan.candidates.len()) {
            Ok(v) => v,
            Err(error) => return Err(error),
        };
        let keys: Vec<f32> = match (plan.selection_bias, bias) {
            (true, Some(bias)) => {
                if bias.len() != scores.len() {
                    return Err(RoutingError::BiasCount {
                        expected: scores.len(),
                        actual: bias.len(),
                    });
                }
                for (candidate, value) in bias.iter().enumerate() {
                    if !value.is_finite() {
                        return Err(RoutingError::NonFiniteBias { candidate });
                    }
                }
                scores.iter().zip(bias).map(|(s, b)| s + b).collect()
            }
            (false, None) => scores.clone(),
            _ => return Err(RoutingError::SelectionBias),
        };
        for (candidate, key) in keys.iter().enumerate() {
            if !key.is_finite() {
                return Err(RoutingError::NonFiniteScore { candidate });
            }
        }
        let mut order: Vec<usize> = (0..keys.len()).collect();
        order.sort_by(|a, b| keys[*b].total_cmp(&keys[*a]).then_with(|| a.cmp(b)));
        order.truncate(plan.top_k);
        decision_from_ids(
            &plan.candidates,
            &order,
            &scores,
            &keys,
            plan.normalization,
            plan.scale(),
        )
    }

    /// Hashed routing: the table `row` of `token` fixes the selected experts in
    /// rank order; the weights gather the unbiased scores at those experts.
    pub fn from_hashed(
        plan: &HashedRoutingPlan,
        token: TokenId,
        logits: &[f32],
        row: &[i64],
    ) -> Result<Self, RoutingError> {
        let ids = match plan.expert_ids(token, row) {
            Ok(v) => v,
            Err(error) => return Err(error),
        };
        let scores = match scores_from_logits(plan.score, logits, plan.candidates.len()) {
            Ok(v) => v,
            Err(error) => return Err(error),
        };
        decision_from_ids(
            &plan.candidates,
            &ids,
            &scores,
            &scores,
            plan.normalization,
            plan.scale(),
        )
    }

    pub fn validate_scored(
        &self,
        candidates: &[WeightGroupId],
        plan: &ScoredRoutingPlan,
    ) -> Result<(), RoutingError> {
        validate_evidence(
            self,
            candidates,
            plan.top_k,
            Ranking::Key {
                biased: plan.selection_bias,
            },
            plan.normalization,
            plan.scale(),
        )
    }

    /// Evidence check for hashed routing. The table fixes the ids, so scores are
    /// not required to descend; weights must match the declared normalization.
    pub fn validate_hashed(
        &self,
        candidates: &[WeightGroupId],
        plan: &HashedRoutingPlan,
    ) -> Result<(), RoutingError> {
        validate_evidence(
            self,
            candidates,
            plan.top_k,
            Ranking::Table,
            plan.normalization,
            plan.scale(),
        )
    }
}
