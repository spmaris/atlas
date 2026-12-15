use super::*;

/// One emitted step's walk-side facts.
struct Emitted {
    input: TokenId,
    at: u64,
    digest: Option<u64>,
    selected: (TokenId, f32),
    summary: crate::TokenSummary,
    latency: u128,
    committed: u64,
}

/// Runs `digest` on a scoped thread while `head` runs on this one.
fn overlapped<D: Send, H>(digest: impl FnOnce() -> D + Send, head: impl FnOnce() -> H) -> (D, H) {
    std::thread::scope(|scope| {
        let worker = scope.spawn(digest);
        let result = head();
        match worker.join() {
            Ok(digest) => (digest, result),
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

fn some(all: Vec<u64>) -> Vec<Option<u64>> {
    all.into_iter().map(Some).collect()
}

/// The logits digest of every row, each row after the first on its own thread.
fn digests(rows: &[Vec<f32>]) -> Vec<u64> {
    let Some((first, rest)) = rows.split_first() else {
        return Vec::new();
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = rest
            .iter()
            .map(|row| scope.spawn(|| crate::logits_digest(row)))
            .collect();
        let mut all = Vec::with_capacity(rows.len());
        all.push(crate::logits_digest(first));
        for worker in workers {
            match worker.join() {
                Ok(digest) => all.push(digest),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        all
    })
}

impl<B: ModelBackend> Runtime<B> {
    /// Records a step as plain greedy generation would and returns the
    /// observer's answer.
    fn qwen4_draft_emit(
        turn: &mut Turn<'_, B::Allocation>,
        emitted: Emitted,
    ) -> Result<GenerationControl, (u64, RuntimeError)> {
        let (selected_token, selected_logit) = emitted.selected;
        turn.tokens.push(selected_token);
        turn.steps.push(GenerationStep {
            input_token: emitted.input,
            position: TokenPosition::new(emitted.at),
            selected_token,
            selected_logit,
            logits_digest: emitted.digest,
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

    fn recycle_rows(
        turn: &mut Turn<'_, B::Allocation>,
        rows: Option<Vec<(Qwen4Hidden<B::Allocation>, TokenId)>>,
    ) {
        for (row, _) in rows.into_iter().flatten() {
            turn.held.state.recycle_hidden(row);
        }
    }

    /// Counts a walk of `drafts` drafted rows that emitted `emitted` steps.
    fn count_walk(stats: &mut DraftStats, drafts: usize, emitted: usize) {
        let accepted = emitted.saturating_sub(1);
        stats.trunk_walks += 1;
        stats.drafted += drafts as u64;
        stats.accepted += accepted as u64;
        stats.rollbacks += drafts.saturating_sub(accepted) as u64;
        if let Some(walks) = stats.walks_by_drafts.get_mut(drafts) {
            *walks += 1;
        }
        if let Some(walks) = stats.walks_by_emitted.get_mut(emitted) {
            *walks += 1;
        }
        for depth in stats.drafted_by_depth.iter_mut().take(drafts) {
            *depth += 1;
        }
        for depth in stats.accepted_by_depth.iter_mut().take(accepted) {
            *depth += 1;
        }
    }

    /// One trunk walk of `input` at the trunk's position and the `drafts`
    /// after it. Rows emit, in order, while the trunk picked each drafted
    /// token for the row before it and the generation goes on; the rows after
    /// the last emitted one are undone. The head then reads the emitted rows
    /// unless the generation ends there.
    pub(super) fn qwen4_draft_step(
        &mut self,
        turn: &mut Turn<'_, B::Allocation>,
        sampler: &mut TokenSampler,
        input: TokenId,
        drafts: &[TokenId],
        (first, end): (u64, u64),
    ) -> Result<Next, (u64, RuntimeError)> {
        let at = turn.held.state.position();
        let token_at = TokenPosition::new(at);
        let mut measured =
            TokenExecution::new(ExecutionContext::new(turn.request.trace(), input, token_at));
        let started = Instant::now();
        let tokens: Vec<TokenId> = std::iter::once(input)
            .chain(drafts.iter().copied())
            .collect();
        let split = match drafts.is_empty() {
            true => None,
            false => Some(&mut *turn.split),
        };
        let walked =
            self.run_qwen4_rows_logits_kept(&tokens, &mut turn.held.state, &mut measured, split);
        let (logits, mut hidden) = walked.map_err(|error| (at, error))?;
        turn.held.ids.push(input);
        if drafts.is_empty()
            && at == first
            && let Some(mark) = turn.held.mark.as_mut()
            && let Err(error) = self.take_qwen4_mark(&mut turn.held.state, mark)
        {
            Self::recycle_all(turn, hidden);
            return Err((at, error));
        }
        let latency = started.elapsed().as_nanos();
        if logits.len() != tokens.len() || hidden.len() != tokens.len() {
            Self::recycle_all(turn, hidden);
            return Err((at, RuntimeError::ForwardContract));
        }
        // The rows to emit: through the first rejected draft or stop token.
        let mut picks = Vec::with_capacity(tokens.len());
        for (offset, row) in logits.iter().enumerate() {
            let pick = match picked(sampler, row, at + offset as u64) {
                Ok(value) => value,
                Err(error) => {
                    Self::recycle_all(turn, hidden);
                    return Err(error);
                }
            };
            picks.push(pick);
            if turn.request.stop_token() == Some(pick.0) || drafts.get(offset) != Some(&pick.0) {
                break;
            }
        }
        let planned = picks.len();
        let spare = hidden.split_off(planned);
        Self::recycle_all(turn, spare);
        let Some(&(last, _)) = picks.last() else {
            Self::recycle_all(turn, hidden);
            return Err((at, RuntimeError::ForwardContract));
        };
        let share = latency / planned as u128;
        measured.summary.execution_nanoseconds =
            share.saturating_sub(measured.summary.preparation_nanoseconds);
        let mut summary = Some(measured.finish());
        let speculate = turn.request.stop_token() != Some(last) && at + (planned as u64) < end;
        let rows: Vec<_> = hidden
            .into_iter()
            .zip(picks.iter().map(|pick| pick.0))
            .collect();
        let flags = turn.committed();
        let digest_rows = || digests(&logits[..planned]);
        let (digests, head, mut rows) = match (speculate, turn.request.logits_digests()) {
            (true, true) => {
                let (digests, head) =
                    overlapped(digest_rows, || self.qwen4_draft_head(turn, rows, flags));
                (some(digests), Some(head), None)
            }
            (true, false) => {
                let head = self.qwen4_draft_head(turn, rows, flags);
                (vec![None; planned], Some(head), None)
            }
            (false, true) => (some(digest_rows()), None, Some(rows)),
            (false, false) => (vec![None; planned], None, Some(rows)),
        };
        let (mut emitted, mut stop) = (0, None);
        for (offset, ((pick, digest), row_input)) in picks
            .iter()
            .zip(digests)
            .zip(tokens.iter().copied())
            .enumerate()
        {
            let row_at = at + offset as u64;
            if offset > 0 {
                turn.held.ids.push(row_input);
            }
            let execution =
                ExecutionContext::new(turn.request.trace(), row_input, TokenPosition::new(row_at));
            let row = Emitted {
                input: row_input,
                at: row_at,
                digest,
                selected: *pick,
                summary: summary
                    .take()
                    .unwrap_or_else(|| TokenExecution::new(execution).finish()),
                latency: match offset + 1 == planned {
                    true => latency - share * (planned as u128 - 1),
                    false => share,
                },
                committed: row_at + 1,
            };
            emitted += 1;
            let control = match Self::qwen4_draft_emit(turn, row) {
                Ok(value) => value,
                Err(error) => {
                    Self::recycle_rows(turn, rows.take());
                    return Err(error);
                }
            };
            if let Some(reason) = ending(turn.request, pick.0, control) {
                stop = Some(reason);
                break;
            }
        }
        Self::count_walk(&mut turn.stats, drafts.len(), emitted);
        let dropped = tokens.len() - emitted;
        if dropped > 0
            && let Err(error) =
                self.undo_qwen4_split_rows(&mut turn.held.state, turn.split, emitted, dropped)
        {
            Self::recycle_rows(turn, rows.take());
            return Err((at, error));
        }
        if let Some(reason) = stop {
            Self::recycle_rows(turn, rows.take());
            return Ok(Next::Stop(reason));
        }
        match (head, rows) {
            (Some(head), _) => Ok(Next::Continue(last, head?)),
            (None, Some(rows)) if at + (planned as u64) < end => {
                let guess = self.qwen4_draft_head(turn, rows, flags)?;
                Ok(Next::Continue(last, guess))
            }
            (None, rows) => {
                Self::recycle_rows(turn, rows);
                Ok(Next::Continue(last, None))
            }
        }
    }
}
