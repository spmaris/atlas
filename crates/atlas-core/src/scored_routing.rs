use std::collections::BTreeSet;

use crate::{ExpertSelection, RoutingDecision, RoutingError, TokenId, WeightGroupId};

/// Torch `F.softplus` defaults: inputs strictly above the threshold are returned unchanged.
const SOFTPLUS_THRESHOLD: f32 = 20.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingScore {
    SqrtSoftplus,
    Softmax,
    Sigmoid,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingWeightNormalization {
    Sum,
    None,
}

fn validate_geometry(
    hidden: u64,
    candidates: &[WeightGroupId],
    top_k: usize,
    scale: f32,
) -> Result<(), RoutingError> {
    if hidden == 0 || candidates.is_empty() {
        return Err(RoutingError::Geometry);
    }
    let count = match u64::try_from(candidates.len()) {
        Ok(v) => v,
        Err(_) => return Err(RoutingError::Geometry),
    };
    match hidden.checked_mul(count).and_then(|v| v.checked_mul(4)) {
        Some(_) => {}
        None => return Err(RoutingError::Geometry),
    }
    if top_k == 0 || top_k > candidates.len() {
        return Err(RoutingError::TopK);
    }
    let mut seen = BTreeSet::new();
    for group in candidates {
        if !seen.insert(*group) {
            return Err(RoutingError::DuplicateCandidate { group: *group });
        }
    }
    if !scale.is_finite() || scale <= 0. {
        return Err(RoutingError::Scale);
    }
    Ok(())
}

fn softplus(x: f32) -> f32 {
    if x > SOFTPLUS_THRESHOLD {
        x
    } else {
        x.exp().ln_1p()
    }
}

fn scores_from_logits(
    score: RoutingScore,
    logits: &[f32],
    expected: usize,
) -> Result<Vec<f32>, RoutingError> {
    if logits.len() != expected {
        return Err(RoutingError::ScoreCount);
    }
    for (candidate, logit) in logits.iter().enumerate() {
        if !logit.is_finite() {
            return Err(RoutingError::NonFiniteScore { candidate });
        }
    }
    Ok(match score {
        RoutingScore::SqrtSoftplus => logits.iter().map(|x| softplus(*x).sqrt()).collect(),
        RoutingScore::Sigmoid => logits.iter().map(|x| 1.0 / (1.0 + (-*x).exp())).collect(),
        RoutingScore::Softmax => {
            let maximum = logits.iter().fold(f32::NEG_INFINITY, |acc, v| acc.max(*v));
            let exps: Vec<f32> = logits.iter().map(|v| (v - maximum).exp()).collect();
            let mut total = 0.0_f32;
            for e in &exps {
                total += e;
            }
            exps.iter().map(|e| e / total).collect()
        }
    })
}

/// Final routing weights from the unbiased scores of the selected experts in
/// rank order: an optional sequential-sum normalization, then the scale.
fn final_weights(
    selected_scores: &[f32],
    normalization: RoutingWeightNormalization,
    scale: f32,
) -> Vec<f32> {
    let mut weights = selected_scores.to_vec();
    if normalization == RoutingWeightNormalization::Sum {
        let mut total = 0.0_f32;
        for w in &weights {
            total += w;
        }
        for w in &mut weights {
            *w /= total;
        }
    }
    for w in &mut weights {
        *w *= scale;
    }
    weights
}

fn decision_from_ids(
    candidates: &[WeightGroupId],
    ids: &[usize],
    scores: &[f32],
    keys: &[f32],
    normalization: RoutingWeightNormalization,
    scale: f32,
) -> Result<RoutingDecision, RoutingError> {
    let selected_scores: Vec<f32> = ids.iter().map(|id| scores[*id]).collect();
    let weights = final_weights(&selected_scores, normalization, scale);
    let mut selected = Vec::with_capacity(ids.len());
    for (rank, ((id, score), weight)) in ids.iter().zip(&selected_scores).zip(&weights).enumerate()
    {
        if !weight.is_finite() {
            return Err(RoutingError::NonFiniteWeight { rank });
        }
        selected.push(
            ExpertSelection::new(candidates[*id], rank, *score, Some(*weight))
                .with_selection_key(keys[*id]),
        );
    }
    Ok(RoutingDecision::new(selected))
}

#[derive(Clone, Copy)]
enum Ranking {
    Table,
    Key { biased: bool },
}

fn validate_evidence(
    decision: &RoutingDecision,
    candidates: &[WeightGroupId],
    top_k: usize,
    ranking: Ranking,
    normalization: RoutingWeightNormalization,
    scale: f32,
) -> Result<(), RoutingError> {
    let selected = &decision.selected;
    if selected.len() != top_k {
        return Err(RoutingError::DecisionContract);
    }
    let key_is_score_required = matches!(ranking, Ranking::Table | Ranking::Key { biased: false });
    let mut seen = BTreeSet::new();
    let mut previous: Option<(f32, usize)> = None;
    for (rank, entry) in selected.iter().enumerate() {
        let ordinal = match candidates.iter().position(|id| *id == entry.group) {
            Some(v) => v,
            None => return Err(RoutingError::DecisionContract),
        };
        let key_is_score = entry.selection_key.to_bits() == entry.raw_score.to_bits();
        if !seen.insert(entry.group)
            || entry.rank != rank
            || !entry.raw_score.is_finite()
            || !entry.selection_key.is_finite()
            || entry.normalized_weight.is_none_or(|w| !w.is_finite())
            || (key_is_score_required && !key_is_score)
        {
            return Err(RoutingError::DecisionContract);
        }
        if matches!(ranking, Ranking::Key { .. }) {
            if previous.is_some_and(|(key, index)| match key.total_cmp(&entry.selection_key) {
                std::cmp::Ordering::Less => true,
                std::cmp::Ordering::Equal => index > ordinal,
                std::cmp::Ordering::Greater => false,
            }) {
                return Err(RoutingError::DecisionContract);
            }
            previous = Some((entry.selection_key, ordinal));
        }
    }
    let raws: Vec<f32> = selected.iter().map(|e| e.raw_score).collect();
    let expected = final_weights(&raws, normalization, scale);
    for (entry, weight) in selected.iter().zip(expected) {
        if entry.normalized_weight.map(f32::to_bits) != Some(weight.to_bits()) {
            return Err(RoutingError::DecisionContract);
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScoredRoutingPlan {
    hidden: u64,
    candidates: Vec<WeightGroupId>,
    top_k: usize,
    score: RoutingScore,
    selection_bias: bool,
    normalization: RoutingWeightNormalization,
    scale: u32,
}

impl ScoredRoutingPlan {
    pub fn new(
        hidden: u64,
        candidates: Vec<WeightGroupId>,
        top_k: usize,
        score: RoutingScore,
        selection_bias: bool,
        normalization: RoutingWeightNormalization,
        scale: f32,
    ) -> Result<Self, RoutingError> {
        match validate_geometry(hidden, &candidates, top_k, scale) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Self {
            hidden,
            candidates,
            top_k,
            score,
            selection_bias,
            normalization,
            scale: scale.to_bits(),
        })
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub fn candidates(&self) -> &[WeightGroupId] {
        &self.candidates
    }
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }
    #[must_use]
    pub const fn score(&self) -> RoutingScore {
        self.score
    }
    #[must_use]
    pub const fn selection_bias(&self) -> bool {
        self.selection_bias
    }
    #[must_use]
    pub const fn normalization(&self) -> RoutingWeightNormalization {
        self.normalization
    }
    #[must_use]
    pub const fn scale(&self) -> f32 {
        f32::from_bits(self.scale)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HashedRoutingPlan {
    hidden: u64,
    candidates: Vec<WeightGroupId>,
    top_k: usize,
    vocabulary: u64,
    score: RoutingScore,
    normalization: RoutingWeightNormalization,
    scale: u32,
}

impl HashedRoutingPlan {
    pub fn new(
        hidden: u64,
        candidates: Vec<WeightGroupId>,
        top_k: usize,
        vocabulary: u64,
        score: RoutingScore,
        normalization: RoutingWeightNormalization,
        scale: f32,
    ) -> Result<Self, RoutingError> {
        if vocabulary == 0 {
            return Err(RoutingError::Geometry);
        }
        let slots = match u64::try_from(top_k) {
            Ok(v) => v,
            Err(_) => return Err(RoutingError::Geometry),
        };
        match vocabulary.checked_mul(slots).and_then(|v| v.checked_mul(8)) {
            Some(_) => {}
            None => return Err(RoutingError::Geometry),
        }
        match validate_geometry(hidden, &candidates, top_k, scale) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        Ok(Self {
            hidden,
            candidates,
            top_k,
            vocabulary,
            score,
            normalization,
            scale: scale.to_bits(),
        })
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u64 {
        self.hidden
    }
    #[must_use]
    pub fn candidates(&self) -> &[WeightGroupId] {
        &self.candidates
    }
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }
    #[must_use]
    pub const fn vocabulary(&self) -> u64 {
        self.vocabulary
    }
    #[must_use]
    pub const fn score(&self) -> RoutingScore {
        self.score
    }
    #[must_use]
    pub const fn normalization(&self) -> RoutingWeightNormalization {
        self.normalization
    }
    #[must_use]
    pub const fn scale(&self) -> f32 {
        f32::from_bits(self.scale)
    }
    pub fn row_index(&self, token: TokenId) -> Result<u64, RoutingError> {
        if token.value() >= self.vocabulary {
            return Err(RoutingError::TokenOutOfVocabulary {
                token: token.value(),
                vocabulary: self.vocabulary,
            });
        }
        Ok(token.value())
    }
    pub fn expert_ids(&self, token: TokenId, row: &[i64]) -> Result<Vec<usize>, RoutingError> {
        match self.row_index(token) {
            Ok(_) => {}
            Err(error) => return Err(error),
        }
        if row.len() != self.top_k {
            return Err(RoutingError::HashedRowLength {
                expected: self.top_k,
                actual: row.len(),
            });
        }
        let mut ids: Vec<usize> = Vec::with_capacity(row.len());
        for (slot, value) in row.iter().enumerate() {
            if *value < 0 {
                return Err(RoutingError::HashedNegativeExpert {
                    slot,
                    value: *value,
                });
            }
            let id = match usize::try_from(*value) {
                Ok(v) if v < self.candidates.len() => v,
                _ => {
                    return Err(RoutingError::HashedExpertOutOfRange {
                        slot,
                        value: *value,
                        candidates: self.candidates.len(),
                    });
                }
            };
            if ids.contains(&id) {
                return Err(RoutingError::HashedDuplicateExpert { candidate: id });
            }
            ids.push(id);
        }
        Ok(ids)
    }
}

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
