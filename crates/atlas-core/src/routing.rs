use crate::WeightGroupId;
use std::collections::BTreeSet;
use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum RoutingError {
    #[error("selected routing evidence contradicts declared order, rank or normalization")]
    DecisionContract,
    #[error("routing geometry is zero or overflows")]
    Geometry,
    #[error("routing top-k is outside the candidate set")]
    TopK,
    #[error("routing repeats candidate {group:?}")]
    DuplicateCandidate { group: WeightGroupId },
    #[error("routing score count differs from its declared candidates")]
    ScoreCount,
    #[error("candidate {candidate} has a non-finite raw score")]
    NonFiniteScore { candidate: usize },
    #[error("routing metadata does not match the router and expert operations")]
    PlanContract,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoutingNormalization {
    None,
    SelectedSoftmax,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RoutingPlan {
    Dense(DenseRoutingPlan),
    Unsupported,
}
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseRoutingPlan {
    hidden_size: u64,
    candidates: Vec<WeightGroupId>,
    top_k: usize,
    normalization: RoutingNormalization,
}
impl DenseRoutingPlan {
    pub fn new(
        hidden_size: u64,
        candidates: Vec<WeightGroupId>,
        top_k: usize,
        normalization: RoutingNormalization,
    ) -> Result<Self, RoutingError> {
        if hidden_size == 0 || candidates.is_empty() {
            return Err(RoutingError::Geometry);
        }
        let count = match u64::try_from(candidates.len()) {
            Ok(v) => v,
            Err(_) => return Err(RoutingError::Geometry),
        };
        match hidden_size
            .checked_mul(count)
            .and_then(|v| v.checked_mul(4))
        {
            Some(_) => {}
            None => return Err(RoutingError::Geometry),
        }
        if top_k == 0 || top_k > candidates.len() {
            return Err(RoutingError::TopK);
        }
        let mut seen = BTreeSet::new();
        for group in &candidates {
            if !seen.insert(*group) {
                return Err(RoutingError::DuplicateCandidate { group: *group });
            }
        }
        Ok(Self {
            hidden_size,
            candidates,
            top_k,
            normalization,
        })
    }
    #[must_use]
    pub const fn hidden_size(&self) -> u64 {
        self.hidden_size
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
    pub const fn normalization(&self) -> RoutingNormalization {
        self.normalization
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertSelection {
    group: WeightGroupId,
    rank: usize,
    raw_score: f32,
    normalized_weight: Option<f32>,
}
impl ExpertSelection {
    #[must_use]
    pub const fn new(
        group: WeightGroupId,
        rank: usize,
        raw_score: f32,
        normalized_weight: Option<f32>,
    ) -> Self {
        Self {
            group,
            rank,
            raw_score,
            normalized_weight,
        }
    }
    #[must_use]
    pub const fn group(self) -> WeightGroupId {
        self.group
    }
    #[must_use]
    pub const fn rank(self) -> usize {
        self.rank
    }
    #[must_use]
    pub const fn raw_score(self) -> f32 {
        self.raw_score
    }
    #[must_use]
    pub const fn normalized_weight(self) -> Option<f32> {
        self.normalized_weight
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct RoutingDecision {
    selected: Vec<ExpertSelection>,
}
impl RoutingDecision {
    pub fn validate_expert_evidence(
        &self,
        candidates: &[WeightGroupId],
        source: crate::RoutingWeightSource,
    ) -> Result<(), RoutingError> {
        if self.selected.is_empty() {
            return Err(RoutingError::DecisionContract);
        }
        let mut previous: Option<(f32, usize)> = None;
        for (rank, e) in self.selected.iter().enumerate() {
            let ordinal = match candidates.iter().position(|id| *id == e.group) {
                Some(v) => v,
                None => return Err(RoutingError::DecisionContract),
            };
            if e.rank != rank
                || !e.raw_score.is_finite()
                || self.selected[..rank].iter().any(|s| s.group == e.group)
                || previous.is_some_and(|(score, index)| {
                    score < e.raw_score || (score == e.raw_score && index > ordinal)
                })
            {
                return Err(RoutingError::DecisionContract);
            }
            match (source, e.normalized_weight) {
                (crate::RoutingWeightSource::Normalized, Some(w)) if w.is_finite() && w >= 0. => {}
                (crate::RoutingWeightSource::Unit | crate::RoutingWeightSource::RawScore, None) => {
                }
                _ => return Err(RoutingError::DecisionContract),
            }
            previous = Some((e.raw_score, ordinal));
        }
        Ok(())
    }
    pub fn validate_selected(
        &self,
        candidates: &[WeightGroupId],
        normalization: RoutingNormalization,
        top_k: Option<usize>,
    ) -> Result<(), RoutingError> {
        if self.selected.is_empty() || top_k.is_some_and(|k| k != self.selected.len()) {
            return Err(RoutingError::DecisionContract);
        }
        let mut seen = BTreeSet::new();
        let mut previous: Option<(f32, usize)> = None;
        for (rank, entry) in self.selected.iter().enumerate() {
            let ordinal = match candidates.iter().position(|id| *id == entry.group) {
                Some(v) => v,
                None => return Err(RoutingError::DecisionContract),
            };
            if !seen.insert(entry.group)
                || entry.rank != rank
                || !entry.raw_score.is_finite()
                || entry
                    .normalized_weight
                    .is_some_and(|v| !v.is_finite() || !(0.0..=1.0).contains(&v))
            {
                return Err(RoutingError::DecisionContract);
            }
            if previous.is_some_and(|(score, index)| {
                score < entry.raw_score || (score == entry.raw_score && index > ordinal)
            }) {
                return Err(RoutingError::DecisionContract);
            }
            previous = Some((entry.raw_score, ordinal));
        }
        match normalization {
            RoutingNormalization::None => {
                if self.selected.iter().any(|e| e.normalized_weight.is_some()) {
                    return Err(RoutingError::DecisionContract);
                }
            }
            RoutingNormalization::SelectedSoftmax => {
                let maximum = match self.selected.first() {
                    Some(v) => v.raw_score,
                    None => return Err(RoutingError::DecisionContract),
                };
                let mut sum = 0_f32;
                for e in &self.selected {
                    sum += (e.raw_score - maximum).exp();
                }
                for e in &self.selected {
                    let expected = (e.raw_score - maximum).exp() / sum;
                    if e.normalized_weight.map(f32::to_bits) != Some(expected.to_bits()) {
                        return Err(RoutingError::DecisionContract);
                    }
                }
            }
        }
        Ok(())
    }
    #[must_use]
    pub const fn new(selected: Vec<ExpertSelection>) -> Self {
        Self { selected }
    }
    #[must_use]
    pub fn selections(&self) -> impl ExactSizeIterator<Item = ExpertSelection> + '_ {
        self.selected.iter().copied()
    }
    #[must_use]
    pub fn selected_groups(&self) -> impl ExactSizeIterator<Item = WeightGroupId> + '_ {
        self.selected.iter().map(|e| e.group)
    }
    pub fn from_scores(plan: &DenseRoutingPlan, scores: &[f32]) -> Result<Self, RoutingError> {
        if scores.len() != plan.candidates.len() {
            return Err(RoutingError::ScoreCount);
        }
        for (candidate, score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err(RoutingError::NonFiniteScore { candidate });
            }
        }
        let mut selected: Vec<ExpertSelection> = Vec::with_capacity(plan.top_k);
        for (group, score) in plan.candidates.iter().zip(scores) {
            let rank = match selected.iter().position(|entry| *score > entry.raw_score) {
                Some(v) => v,
                None => selected.len(),
            };
            if rank < plan.top_k {
                if selected.len() == plan.top_k {
                    selected.truncate(plan.top_k - 1);
                }
                selected.insert(rank, ExpertSelection::new(*group, rank, *score, None));
            }
        }
        for (rank, entry) in selected.iter_mut().enumerate() {
            entry.rank = rank;
        }
        if plan.normalization == RoutingNormalization::SelectedSoftmax {
            let maximum = match selected.first() {
                Some(v) => v.raw_score,
                None => return Err(RoutingError::TopK),
            };
            let mut sum = 0_f32;
            for entry in &mut selected {
                let weight = (entry.raw_score - maximum).exp();
                entry.normalized_weight = Some(weight);
                sum += weight;
            }
            for entry in &mut selected {
                if let Some(weight) = entry.normalized_weight {
                    entry.normalized_weight = Some(weight / sum);
                }
            }
        }
        Ok(Self { selected })
    }
}
