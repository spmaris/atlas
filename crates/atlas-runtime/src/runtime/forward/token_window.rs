use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Closes the token window opened before the forward walk. The final flush
    /// confirms every launch of the token finished and releases what it
    /// retired; a prefill walk has no logits to release. A failed walk drains
    /// its slots first (they retire under the window) and reports a failed
    /// flush only, so the walk's error wins. With no window open the result
    /// passes through untouched.
    pub(super) fn settle_token_window(
        &mut self,
        result: Result<Option<(ActivationId, TokenId)>, RuntimeError>,
        slots: &mut [Option<ActivationId>; 4],
        token: &mut TokenExecution,
    ) -> Result<Option<(ActivationId, TokenId)>, RuntimeError> {
        if !self.token_deferral_open() {
            return result;
        }
        let last_operation = self.plan.operations().len().saturating_sub(1);
        match result {
            Ok(None) => {
                let flushed = self.flush_into_token(last_operation);
                self.end_token_window(token);
                match flushed {
                    Ok(()) => Ok(None),
                    Err(error) => {
                        token.summary.failed = true;
                        Err(error)
                    }
                }
            }
            Ok(Some((logits, selected_token))) => {
                let flushed = self.flush_into_token(last_operation);
                self.end_token_window(token);
                match flushed {
                    Ok(()) => Ok(Some((logits, selected_token))),
                    Err(error) => {
                        token.summary.failed = true;
                        // The window is closed: the logits release at once. The
                        // failed wait left queued work unconfirmed, so this
                        // release is safe only because a backend release waits
                        // for outstanding device work (the contract of
                        // `release_device_allocation`; ROCm meets it because
                        // `hipFree` synchronizes). The failed wait's error is
                        // the one returned.
                        match self.evict_activation(logits) {
                            Ok(_) => Err(error),
                            Err(secondary) => Err(RuntimeError::ForwardCleanup {
                                primary: Box::new(error),
                                secondary: Box::new(secondary),
                            }),
                        }
                    }
                }
            }
            Err(primary) => {
                token.summary.failed = true;
                let drained = self.drain_forward_slots(slots, Some(primary), token);
                match self.flush_into_token(last_operation) {
                    Ok(()) => {}
                    Err(error) => tracing::error!(
                        error = %error,
                        "deferred barrier failed after a token failure"
                    ),
                }
                self.end_token_window(token);
                Err(match drained {
                    Some(error) => error,
                    None => RuntimeError::ForwardContract,
                })
            }
        }
    }

    pub(super) fn drain_forward_slots(
        &mut self,
        slots: &mut [Option<ActivationId>; 4],
        mut primary: Option<RuntimeError>,
        token: &mut TokenExecution,
    ) -> Option<RuntimeError> {
        for slot in slots {
            if let Some(id) = slot.take() {
                match self.evict_activation(id) {
                    Ok(_) => token.cleanup(CleanupStatus::Released),
                    Err(secondary) => {
                        token.cleanup(CleanupStatus::Failed);
                        primary = Some(match primary {
                            Some(first) => RuntimeError::ForwardCleanup {
                                primary: Box::new(first),
                                secondary: Box::new(secondary),
                            },
                            None => secondary,
                        });
                    }
                }
            }
        }
        primary
    }

    fn end_token_window(&mut self, token: &mut TokenExecution) {
        let nanoseconds = self.close_token_deferral();
        crate::observability::add_time(
            &mut token.summary.barrier_nanoseconds,
            nanoseconds,
            &mut token.summary.measurement_saturated,
        );
    }
}
