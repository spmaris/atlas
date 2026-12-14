use super::*;
use crate::runtime::qwen4::{Held, Qwen4Hidden, Qwen4Split};
use crate::{DraftHook, DraftStats, TokenSampler, draft_top1};

/// One drafting generation's moving parts.
struct Turn<'a, A> {
    request: &'a GenerationRequest,
    observer: &'a mut dyn GenerationObserver,
    held: &'a mut Held<A>,
    tokens: &'a mut Vec<TokenId>,
    steps: &'a mut Vec<GenerationStep>,
    split: &'a mut Qwen4Split<A>,
    stats: DraftStats,
    tau: f32,
    hook: Option<DraftHook>,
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

    /// `qwen4_loop` with the draft head: each step may walk the head's guess
    /// for the next token as a second row and keep it when the trunk picks
    /// that token. Every step is the one plain greedy generation emits.
    pub(super) fn qwen4_draft_loop(
        &mut self,
        request: &GenerationRequest,
        observer: &mut dyn GenerationObserver,
        held: &mut Held<B::Allocation>,
        reused: u64,
        output: (&mut Vec<TokenId>, &mut Vec<GenerationStep>),
        tau: f32,
    ) -> Looped {
        let mut split = self
            .new_qwen4_split(&mut held.state, 1)
            .map_err(|error| (reused, error))?;
        let mut turn = Turn {
            request,
            observer,
            held,
            tokens: output.0,
            steps: output.1,
            split: &mut split,
            stats: DraftStats::default(),
            tau,
            hook: self.draft_hook,
        };
        let looped = self.qwen4_draft_turn(&mut turn, reused);
        let stats = turn.stats;
        let position = turn.held.state.position();
        self.draft_stats = Some(stats);
        match (looped, self.release_qwen4_split(split)) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err((position, error)),
            (Ok(value), Ok(())) => Ok(value),
        }
    }

    fn qwen4_draft_head(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        rows: Vec<(Qwen4Hidden<B::Allocation>, TokenId)>,
    ) -> Result<Option<(TokenId, f32)>, (u64, RuntimeError)> {
        let started = Instant::now();
        let state = &mut turn.held.state;
        // Without a threshold only the top token matters, picked on the device.
        let top = match turn.tau > 0.0 {
            true => self
                .run_qwen4_draft_rows(rows, state)
                .map(|logits| draft_top1(&logits)),
            false => self
                .run_qwen4_draft_pick(rows, state)
                .map(|token| token.map(|token| (token, 1.0))),
        };
        let top = top.map_err(|error| (state.position(), error))?;
        turn.stats.head_calls += 1;
        turn.stats.head_nanoseconds += started.elapsed().as_nanos();
        Ok(top)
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
                draft = self.qwen4_draft_head(turn, rows)?;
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
        while at < end {
            let proposed = match turn.hook {
                Some(hook) => hook(at, draft.map(|(token, _)| token)),
                None => draft
                    .filter(|(_, probability)| *probability >= turn.tau)
                    .map(|(token, _)| token),
            };
            let marking = at == first && turn.held.mark.is_some();
            let room = at + 2 <= turn.held.state.context_capacity() && end - at >= 2;
            let next = match proposed.filter(|_| room && !marking) {
                Some(guess) => self.qwen4_draft_pair(turn, &mut sampler, (input, guess), end)?,
                None => self.qwen4_draft_single(turn, &mut sampler, input, (first, end))?,
            };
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
