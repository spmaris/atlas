use super::*;
use crate::draft_adaptive::{Adaptive, Tables, Walk, bin_of};
use crate::runtime::qwen4::{Held, Qwen4Hidden, Qwen4Split};
use crate::{DraftHook, DraftPolicy, DraftStats, TokenSampler};

/// One drafting generation's moving parts.
struct Turn<'a, A> {
    request: &'a GenerationRequest,
    observer: &'a mut dyn GenerationObserver,
    held: &'a mut Held<A>,
    tokens: &'a mut Vec<TokenId>,
    steps: &'a mut Vec<GenerationStep>,
    split: &'a mut Qwen4Split<A>,
    stats: DraftStats,
    policy: DraftPolicy,
    hook: Option<DraftHook>,
    /// The adaptive policy, when the request asks for it, and the walk it
    /// last planned.
    adaptive: Option<(Adaptive, Walk)>,
    /// The last head call's kept streams with the head position after it.
    bundle: Option<(u64, Qwen4Hidden<A>)>,
}

impl<A> Turn<'_, A> {
    /// The head flags of a call on committed rows: the top probability when
    /// a threshold gates the first draft, and the streams when drafts chain.
    fn committed(&self) -> (bool, bool) {
        (
            self.policy.tau > 0.0 || self.adaptive.is_some(),
            self.policy.depth > 1,
        )
    }
}

type Looped = Result<(GenerationStopReason, u64), (u64, RuntimeError)>;

/// How a step's emitted token ends the generation, if it does.
fn ending(
    request: &GenerationRequest,
    selected: TokenId,
    control: GenerationControl,
) -> Option<GenerationStopReason> {
    if request.stop_token() == Some(selected) {
        return Some(GenerationStopReason::StopToken);
    }
    (control == GenerationControl::Stop).then_some(GenerationStopReason::Observer)
}

fn picked(
    sampler: &mut TokenSampler,
    logits: &[f32],
    position: u64,
) -> Result<(TokenId, f32), (u64, RuntimeError)> {
    let selected = sampler
        .next_choice()
        .select(logits)
        .map_err(|error| (position, error))?;
    usize::try_from(selected.value())
        .ok()
        .and_then(|index| logits.get(index))
        .map(|logit| (selected, *logit))
        .ok_or((position, RuntimeError::ForwardContract))
}

impl<B: ModelBackend> Runtime<B> {
    /// Sets the hook choosing drafted rows in place of the head's top token,
    /// for tests that force accepted and rejected drafts.
    #[doc(hidden)]
    pub fn set_qwen4_draft_hook(&mut self, hook: Option<DraftHook>) {
        self.draft_hook = hook;
    }

    /// What drafting did in the last generation; `None` when it did not draft.
    #[must_use]
    pub const fn qwen4_draft_stats(&self) -> Option<DraftStats> {
        self.draft_stats
    }

    /// The wall time of each trunk walk of the last drafting generation: the
    /// chained head calls before it, the trunk walk, and the head call on its
    /// emitted rows.
    #[must_use]
    pub fn qwen4_draft_walk_nanoseconds(&self) -> &[u64] {
        &self.draft_walks
    }

    /// `qwen4_loop` with the draft head: each step may walk the head's guess
    /// for the next token, and up to `policy.depth` chained guesses, as rows
    /// after the trunk's and keep each while the trunk picks its token.
    /// Every step is the one plain greedy generation emits.
    pub(super) fn qwen4_draft_loop(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        held: &mut Held<B::Allocation>,
        reused: u64,
        output: (&mut Vec<TokenId>, &mut Vec<GenerationStep>),
        policy: DraftPolicy,
    ) -> Looped {
        let slots = usize::try_from(policy.depth).unwrap_or(1).max(1);
        let mut split = self
            .new_qwen4_split(&mut held.state, slots)
            .map_err(|error| (reused, error))?;
        let mut turn = Turn {
            request,
            observer,
            held,
            tokens: output.0,
            steps: output.1,
            split: &mut split,
            stats: DraftStats::default(),
            policy,
            hook: self.draft_hook,
            adaptive: request
                .draft_adaptive()
                .then(|| (Adaptive::new(Tables::PRIOR), Walk::default())),
            bundle: None,
        };
        let looped = self.qwen4_draft_turn(&mut turn, reused);
        if let Some((_, streams)) = turn.bundle.take() {
            turn.held.state.recycle_hidden(streams);
        }
        let stats = turn.stats;
        let position = turn.held.state.position();
        self.draft_stats = Some(stats);
        match (looped, self.release_qwen4_split(split)) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err((position, error)),
            (Ok(value), Ok(())) => Ok(value),
        }
    }

    /// The draft head on `rows` with `flags` (probability, keep): its top
    /// token, the kept streams replacing the turn's.
    fn qwen4_draft_head(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
        flags: (bool, bool),
    ) -> Result<Option<(TokenId, f32)>, (u64, RuntimeError)> {
        let started = Instant::now();
        let state = &mut turn.held.state;
        if let Some((_, streams)) = turn.bundle.take() {
            state.recycle_hidden(streams);
        }
        let (top, streams) = self
            .run_qwen4_draft_top(rows, state, flags)
            .map_err(|error| (state.position(), error))?;
        turn.stats.head_calls += 1;
        turn.stats.head_nanoseconds += started.elapsed().as_nanos();
        match (streams, state.draft_position()) {
            (Some(streams), Some(seat)) => turn.bundle = Some((seat, streams)),
            (Some(streams), None) => state.recycle_hidden(streams),
            (None, _) => {}
        }
        Ok(top)
    }

    /// The rows to draft after the trunk's row at `at`, at most `most`: the
    /// first from the head's guess `top` (gated by `tau`), each further one
    /// from a head call on the streams the head kept for the row before it
    /// (gated by `p_min`); the first that fails ends the chain. The head's
    /// position goes back to where it stood, so it reads only committed rows.
    fn qwen4_draft_chain(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        top: Option<(TokenId, f32)>,
        at: u64,
        most: usize,
    ) -> Result<Vec<TokenId>, (u64, RuntimeError)> {
        let (mut drafts, mut top) = (Vec::new(), top);
        let seat = turn.held.state.draft_position();
        let (mut chained, mut failed) = (false, None);
        let mut planned = Walk::default();
        while drafts.len() < most {
            let floor = match drafts.is_empty() {
                true => turn.policy.tau,
                false => turn.policy.p_min,
            };
            let bin = top.map(|(_, probability)| bin_of(probability));
            let proposed = match (turn.hook, &turn.adaptive) {
                (Some(hook), _) => hook(at + drafts.len() as u64, top.map(|(token, _)| token)),
                (None, Some((adaptive, _))) => top
                    .filter(|_| {
                        bin.is_some_and(|bin| {
                            adaptive.keeps(&planned.bins, bin, planned.calls, most)
                        })
                    })
                    .map(|(token, _)| token),
                (None, None) => top
                    .filter(|(_, probability)| *probability >= floor)
                    .map(|(token, _)| token),
            };
            let Some(token) = proposed else { break };
            drafts.push(token);
            planned.bins.push(bin.unwrap_or(0));
            if drafts.len() == most {
                break;
            }
            // A chained call is paid only for a proposal the policy would keep.
            if let Some((adaptive, _)) = &turn.adaptive
                && turn.hook.is_none()
                && !adaptive.extends(&planned.bins, planned.calls, most)
            {
                break;
            }
            let streams = match turn.bundle.take() {
                Some((from, streams)) if Some(from) == turn.held.state.draft_position() => streams,
                Some((_, streams)) => {
                    turn.held.state.recycle_hidden(streams);
                    break;
                }
                None => break,
            };
            if !chained
                && let Err(error) = self.save_split_tails(&mut turn.held.state, turn.split, most)
            {
                turn.held.state.recycle_hidden(streams);
                failed = Some((turn.held.state.position(), error));
                break;
            }
            chained = true;
            planned.calls += 1;
            let flags = (
                turn.policy.p_min > 0.0 || turn.adaptive.is_some(),
                drafts.len() + 1 < most,
            );
            match self.qwen4_draft_head(turn, vec![(streams, token)], flags) {
                Ok(next) => top = next,
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        if chained {
            if let Some((_, streams)) = turn.bundle.take() {
                turn.held.state.recycle_hidden(streams);
            }
            let state = &mut turn.held.state;
            if let (Some(seat), Some(end)) = (seat, state.draft_position()) {
                state.seat_draft(seat);
                // The chained rows wrote the head's indexer tail past `seat`.
                let undone = self.restore_split_tails(state, turn.split, (end, end - seat));
                if let (Err(error), None) = (undone, &failed) {
                    failed = Some((state.position(), error));
                }
            }
        }
        if let Some((_, walk)) = turn.adaptive.as_mut() {
            *walk = planned;
        }
        match failed {
            Some(error) => Err(error),
            None => Ok(drafts),
        }
    }

    fn qwen4_draft_turn(&mut self, turn: &mut Turn<'_, B::Allocation>, reused: u64) -> Looped {
        let request = turn.request;
        let (last, earlier) = match request.prompt().split_last() {
            Some(value) => value,
            None => return Err((0, RuntimeError::ForwardContract)),
        };
        let skip = usize::try_from(reused).unwrap_or(usize::MAX);
        let chunk = usize::try_from(self.prompt_chunk).unwrap_or(usize::MAX);
        let prefill_started = Instant::now();
        turn.held.state.seat_draft(reused);
        let mut draft = None;
        let mut position = reused;
        for rows in earlier.get(skip..).unwrap_or_default().chunks(chunk.max(1)) {
            let taken = (position..)
                .take(rows.len())
                .position(|at| turn.observer.prompt_token(at) == GenerationControl::Stop)
                .unwrap_or(rows.len());
            if let Some(run) = rows.get(..taken).filter(|run| !run.is_empty()) {
                let hidden = self
                    .run_qwen4_prompt_chunk_kept(run, &mut turn.held.state)
                    .map_err(|error| (position, error))?;
                turn.held.ids.extend_from_slice(run);
                let start = usize::try_from(position).unwrap_or(usize::MAX);
                let next = request
                    .prompt()
                    .get(start + 1..start + 1 + run.len())
                    .ok_or((position, RuntimeError::ForwardContract))?;
                let rows = hidden.into_iter().zip(next.iter().copied()).collect();
                let flags = turn.committed();
                // The head reads the prompt here, so its sums are a prompt read's.
                draft =
                    self.with_ordered_sums(|runtime| runtime.qwen4_draft_head(turn, rows, flags))?;
            }
            if taken < rows.len() {
                return Ok((
                    GenerationStopReason::Observer,
                    nanoseconds(prefill_started.elapsed()),
                ));
            }
            position += rows.len() as u64;
        }
        let first = match u64::try_from(earlier.len()) {
            Ok(value) => value,
            Err(_) => return Err((0, RuntimeError::ForwardContract)),
        };
        if turn.observer.prompt_token(first) == GenerationControl::Stop {
            return Ok((
                GenerationStopReason::Observer,
                nanoseconds(prefill_started.elapsed()),
            ));
        }
        let prompt_nanoseconds = nanoseconds(prefill_started.elapsed());
        let end = first.saturating_add(request.max_generated_tokens());
        let mut sampler = TokenSampler::new(request.selection());
        let mut input = *last;
        let mut at = first;
        self.draft_walks.clear();
        while at < end {
            let walk_started = Instant::now();
            // A marking step walks alone; a walk stays within the context and the token limit.
            let marking = at == first && turn.held.mark.is_some();
            let room = turn.held.state.context_capacity().min(end);
            let most = match marking {
                true => 0,
                false => usize::try_from(room.saturating_sub(at + 1))
                    .unwrap_or(usize::MAX)
                    .min(usize::try_from(turn.policy.depth).unwrap_or(1)),
            };
            let drafts = self.qwen4_draft_chain(turn, draft, at, most)?;
            let accepted_before = turn.stats.accepted;
            let next = self.qwen4_draft_step(turn, &mut sampler, input, &drafts, (first, end))?;
            if let Some((adaptive, walk)) = turn.adaptive.as_mut() {
                let accepted = turn.stats.accepted - accepted_before;
                adaptive.observe(walk, usize::try_from(accepted).unwrap_or(usize::MAX));
            }
            self.draft_walks.push(nanoseconds(walk_started.elapsed()));
            match next {
                Next::Stop(reason) => return Ok((reason, prompt_nanoseconds)),
                Next::Continue(token, guess) => {
                    input = token;
                    draft = guess;
                    at = turn.held.state.position();
                }
            }
        }
        Ok((GenerationStopReason::TokenLimit, prompt_nanoseconds))
    }
}

/// Where a decode step leaves the generation: stopped, or the next input
/// token with the head's guess for the token after it.
pub(super) enum Next {
    Stop(GenerationStopReason),
    Continue(TokenId, Option<(TokenId, f32)>),
}

mod steps;
