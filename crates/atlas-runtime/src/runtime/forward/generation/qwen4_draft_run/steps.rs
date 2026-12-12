use super::*;

/// One emitted step's walk-side facts.
struct Emitted<'l> {
    input: TokenId,
    at: u64,
    logits: &'l [f32],
    selected: (TokenId, f32),
    summary: crate::TokenSummary,
    latency: u128,
    committed: u64,
}

impl<B: ModelBackend> Runtime<B> {
    /// Records a step as plain greedy generation would and returns the
    /// observer's answer.
    fn qwen4_draft_emit(
        turn: &mut Turn<'_, B::Allocation>,
        emitted: Emitted<'_>,
    ) -> Result<GenerationControl, (u64, RuntimeError)> {
        let (selected_token, selected_logit) = emitted.selected;
        turn.tokens.push(selected_token);
        turn.steps.push(GenerationStep {
            input_token: emitted.input,
            position: TokenPosition::new(emitted.at),
            selected_token,
            selected_logit,
            logits_digest: crate::logits_digest(emitted.logits),
            summary: emitted.summary,
            latency_nanoseconds: emitted.latency,
            kv_committed_rows: emitted.committed,
            kv_capacity_rows: turn.held.state.context_capacity(),
        });
        match turn.steps.last() {
            Some(step) => Ok(turn.observer.generated(step)),
            None => Err((emitted.at, RuntimeError::ForwardContract)),
        }
    }

    fn recycle_all(turn: &mut Turn<'_, B::Allocation>, hidden: Vec<Qwen4Hidden<B::Allocation>>) {
        for row in hidden {
            turn.held.state.recycle_hidden(row);
        }
    }

    /// One row at the trunk's position, then the head on it unless the
    /// generation ends there.
    pub(super) fn qwen4_draft_single(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        sampler: &mut TokenSampler,
        input: TokenId,
        (first, end): (u64, u64),
    ) -> Result<Next, (u64, RuntimeError)> {
        let at = turn.held.state.position();
        let token_at = TokenPosition::new(at);
        let mut measured =
            TokenExecution::new(ExecutionContext::new(turn.request.trace(), input, token_at));
        let started = Instant::now();
        let (logits, mut hidden) = self
            .run_qwen4_rows_logits_kept(&[input], &mut turn.held.state, &mut measured, None)
            .map_err(|error| (at, error))?;
        turn.held.ids.push(input);
        turn.stats.trunk_walks += 1;
        if at == first
            && let Some(mark) = turn.held.mark.as_mut()
            && let Err(error) = self.take_qwen4_mark(&mut turn.held.state, mark)
        {
            Self::recycle_all(turn, hidden);
            return Err((at, error));
        }
        let latency = started.elapsed().as_nanos();
        measured.summary.execution_nanoseconds =
            latency.saturating_sub(measured.summary.preparation_nanoseconds);
        let (logits, row) = match (logits.first(), hidden.pop()) {
            (Some(logits), Some(row)) if hidden.is_empty() => (logits, row),
            (_, row) => {
                Self::recycle_all(turn, hidden.into_iter().chain(row).collect());
                return Err((at, RuntimeError::ForwardContract));
            }
        };
        let selected = match picked(sampler, logits, at) {
            Ok(value) => value,
            Err(error) => {
                turn.held.state.recycle_hidden(row);
                return Err(error);
            }
        };
        let emitted = Emitted {
            input,
            at,
            logits,
            selected,
            summary: measured.finish(),
            latency,
            committed: turn.held.state.position(),
        };
        let control = Self::qwen4_draft_emit(turn, emitted);
        let stop = control.map(|control| ending(turn.request, selected.0, control));
        match stop {
            Ok(None) if at + 1 < end => {
                let guess = self.qwen4_draft_head(turn, vec![(row, selected.0)])?;
                Ok(Next::Continue(selected.0, guess))
            }
            other => {
                turn.held.state.recycle_hidden(row);
                match other? {
                    Some(reason) => Ok(Next::Stop(reason)),
                    None => Ok(Next::Continue(selected.0, None)),
                }
            }
        }
    }

    /// The trunk's row and the drafted row in one walk. The drafted row
    /// stays when the trunk picks its token and the generation goes on;
    /// otherwise it is undone and only the trunk's row is emitted.
    pub(super) fn qwen4_draft_pair(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        sampler: &mut TokenSampler,
        (input, guess): (TokenId, TokenId),
        end: u64,
    ) -> Result<Next, (u64, RuntimeError)> {
        let at = turn.held.state.position();
        let token_at = TokenPosition::new(at);
        let mut measured =
            TokenExecution::new(ExecutionContext::new(turn.request.trace(), input, token_at));
        let started = Instant::now();
        let walked = self.run_qwen4_rows_logits_kept(
            &[input, guess],
            &mut turn.held.state,
            &mut measured,
            Some(&mut *turn.split),
        );
        let (logits, mut hidden) = walked.map_err(|error| (at, error))?;
        turn.held.ids.push(input);
        turn.stats.trunk_walks += 1;
        turn.stats.drafted += 1;
        let latency = started.elapsed().as_nanos();
        let (second, first) = (hidden.pop(), hidden.pop());
        let (Some(first), Some(second), [logits_a, logits_b]) = (first, second, logits.as_slice())
        else {
            return Err((at, RuntimeError::ForwardContract));
        };
        let selected = picked(sampler, logits_a, at)?;
        let accepted = selected.0 == guess;
        let share = if accepted { latency / 2 } else { latency };
        measured.summary.execution_nanoseconds =
            share.saturating_sub(measured.summary.preparation_nanoseconds);
        let emitted = Emitted {
            input,
            at,
            logits: logits_a,
            selected,
            summary: measured.finish(),
            latency: share,
            committed: at + 1,
        };
        let control = Self::qwen4_draft_emit(turn, emitted)?;
        let stop = ending(turn.request, selected.0, control);
        if !accepted || stop.is_some() {
            turn.stats.rollbacks += 1;
            turn.held.state.recycle_hidden(second);
            if let Err(error) = self.undo_qwen4_split_row(&mut turn.held.state, turn.split) {
                turn.held.state.recycle_hidden(first);
                return Err((at, error));
            }
            if let Some(reason) = stop {
                turn.held.state.recycle_hidden(first);
                return Ok(Next::Stop(reason));
            }
            let guess = self.qwen4_draft_head(turn, vec![(first, selected.0)])?;
            return Ok(Next::Continue(selected.0, guess));
        }
        turn.stats.accepted += 1;
        turn.held.ids.push(guess);
        let next = match picked(sampler, logits_b, at + 1) {
            Ok(value) => value,
            Err(error) => {
                Self::recycle_all(turn, vec![first, second]);
                return Err(error);
            }
        };
        let execution =
            ExecutionContext::new(turn.request.trace(), guess, TokenPosition::new(at + 1));
        let emitted = Emitted {
            input: guess,
            at: at + 1,
            logits: logits_b,
            selected: next,
            summary: TokenExecution::new(execution).finish(),
            latency: latency - share,
            committed: turn.held.state.position(),
        };
        let control = Self::qwen4_draft_emit(turn, emitted);
        let stop = control.map(|control| ending(turn.request, next.0, control));
        match stop {
            Ok(None) if at + 2 < end => {
                let rows = vec![(first, selected.0), (second, next.0)];
                let guess = self.qwen4_draft_head(turn, rows)?;
                Ok(Next::Continue(next.0, guess))
            }
            other => {
                Self::recycle_all(turn, vec![first, second]);
                match other? {
                    Some(reason) => Ok(Next::Stop(reason)),
                    None => Ok(Next::Continue(next.0, None)),
                }
            }
        }
    }
}
