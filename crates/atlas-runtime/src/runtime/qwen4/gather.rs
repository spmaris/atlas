use atlas_backend::{DeviceAllocationView, DeviceAllocationViewMut, GreedyPick, ModelBackend};
use atlas_core::{StoredDType, TensorRole, WeightGroupId};

use super::kernels::{Kernels, Site, step, undo, undo_bk};
use super::lifecycle::need;
use super::streams::{StreamOutput, StreamWants, picked_token};
use crate::RuntimeError;

/// What a walk's language-model head is asked for.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Pick {
    /// Every row's logits on the host.
    Logits,
    /// Several rows' greedy picks made on the device where the weights allow
    /// and the draft head's tops; else the logits.
    Greedy,
    /// What each row wants, the tokens picked on the device where the weights allow.
    Each,
}

/// What the language-model head of several rows produced: greedy picks made on the device, picks with
/// their probabilities made on the device, logits, or what each row wants.
pub(super) enum Picked {
    Picks(Vec<GreedyPick>),
    Tops(Vec<(GreedyPick, f32)>),
    Logits(Vec<Vec<f32>>),
    Each(Vec<StreamOutput>),
}

/// Fewest rows of a step whose tokens the device picks. On an RX 7900 XTX picking
/// two on the device made a decode step 2 % slower than reading their logits, four
/// were even and eight 2 % faster.
const DEVICE_PICK_ROWS: usize = 5;

/// Whether one launch projects several rows by weights of this type.
const fn grouped(dtype: StoredDType) -> bool {
    matches!(
        dtype,
        StoredDType::Bf16 | StoredDType::F32 | StoredDType::I8
    )
}

impl<B: ModelBackend> Kernels<'_, B> {
    /// The first `count` floats of every buffer of `outs` side by side in one
    /// buffer; the buffers go back to the pool.
    fn join_rows_f32(
        &mut self,
        mut outs: Vec<B::Allocation>,
        count: usize,
    ) -> Result<B::Allocation, RuntimeError> {
        let bytes = count as u64 * 4;
        let rows = outs.len();
        let joined = undo!(self, outs, self.take(Site::Router, bytes * rows as u64));
        let mut held = vec![joined];
        let mut copied = Ok(());
        for (index, out) in outs.iter().enumerate() {
            let source = DeviceAllocationView::new(out, 0, bytes);
            let at = index as u64 * bytes;
            let destination = DeviceAllocationViewMut::new(&mut held[0], at, bytes);
            copied = match (source, destination) {
                (Ok(source), Ok(destination)) => {
                    self.memory.execute_device_copy(source, destination)
                }
                (Err(error), _) | (_, Err(error)) => Err(error),
            };
            if copied.is_err() {
                break;
            }
        }
        self.recycle(&mut outs);
        undo_bk!(self, held, Site::Router, copied);
        need(held.pop())
    }

    /// The first `count` floats of every buffer of `outs`, in order, through
    /// one transfer that waits on the device once; the buffers go back to the pool.
    pub(super) fn read_rows_f32(
        &mut self,
        outs: Vec<B::Allocation>,
        count: usize,
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        let bytes = count as u64 * 4;
        let rows = outs.len();
        let joined = step!(self.join_rows_f32(outs, count));
        let mut held = vec![joined];
        let source = undo_bk!(
            self,
            held,
            Site::Router,
            DeviceAllocationView::new(&held[0], 0, bytes * rows as u64)
        );
        let read = undo_bk!(
            self,
            held,
            Site::Router,
            self.memory.begin_read_f32(source, count * rows)
        );
        let host = undo_bk!(
            self,
            held,
            Site::Router,
            self.memory.finish_read_f32_rows(read, count * rows, count)
        );
        self.recycle(&mut held);
        Ok(host)
    }

    /// The greedy pick of the first `count` floats of every buffer of `outs`,
    /// reduced on the device; the buffers go back to the pool.
    fn pick_rows_f32(
        &mut self,
        outs: Vec<B::Allocation>,
        count: usize,
    ) -> Result<Vec<GreedyPick>, RuntimeError> {
        let bytes = count as u64 * 4;
        let rows = outs.len();
        let joined = step!(self.join_rows_f32(outs, count));
        let mut held = vec![joined];
        let source = undo_bk!(
            self,
            held,
            Site::Router,
            DeviceAllocationView::new(&held[0], 0, bytes * rows as u64)
        );
        let picks = undo_bk!(
            self,
            held,
            Site::Router,
            self.memory.greedy_rows(source, count, rows)
        );
        self.recycle(&mut held);
        Ok(picks)
    }

    /// The pick and softmax probability of the first `count` floats of every
    /// buffer of `outs`, reduced on the device; the buffers go back to the pool.
    pub(super) fn top_rows_f32(
        &mut self,
        outs: Vec<B::Allocation>,
        count: usize,
    ) -> Result<Vec<(GreedyPick, f32)>, RuntimeError> {
        let bytes = count as u64 * 4;
        let rows = outs.len();
        let joined = step!(self.join_rows_f32(outs, count));
        let mut held = vec![joined];
        let source = undo_bk!(
            self,
            held,
            Site::Router,
            DeviceAllocationView::new(&held[0], 0, bytes * rows as u64)
        );
        let tops = undo_bk!(
            self,
            held,
            Site::Router,
            self.memory.top1_rows(source, count, rows)
        );
        self.recycle(&mut held);
        Ok(tops)
    }

    /// `lm_head` of every input in one projection launch. The logits of the inputs
    /// that want a token stay on the device, which picks it; only the others' logits
    /// come back. For fewer than `DEVICE_PICK_ROWS` tokens, or where the weights do not
    /// allow it, the host picks, by the same rule.
    pub(super) fn lm_head_each(
        &mut self,
        group: WeightGroupId,
        inputs: &[&B::Allocation],
        hidden: u64,
        wants: &[StreamWants],
    ) -> Result<Vec<StreamOutput>, RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let vocabulary = match w.shape.first() {
            Some(v) => *v,
            None => return Err(RuntimeError::ForwardContract),
        };
        if !grouped(w.dtype) || vocabulary == 0 {
            let mut outputs = Vec::with_capacity(inputs.len());
            for (input, wants) in inputs.iter().zip(wants) {
                outputs.push(wants.output(step!(self.lm_head(group, input, hidden))));
            }
            return Ok(outputs);
        }
        let outs = step!(self.lin_group_rows(inputs, &[(&w, vocabulary)], hidden));
        let outs: Vec<_> = outs.into_iter().flatten().collect();
        let count = vocabulary as usize;
        let tokens = wants.iter().filter(|wants| **wants == StreamWants::Token);
        if tokens.count() < DEVICE_PICK_ROWS {
            let logits = step!(self.read_rows_f32(outs, count)).into_iter();
            let outputs = logits
                .zip(wants)
                .map(|(logits, wants)| wants.output(logits));
            return Ok(outputs.collect());
        }
        let (mut picked, mut read) = (Vec::new(), Vec::new());
        for (out, wants) in outs.into_iter().zip(wants) {
            match wants {
                StreamWants::Token => picked.push(out),
                StreamWants::Nothing | StreamWants::Logits => read.push(out),
            }
        }
        let picks = undo!(self, read, self.pick_rows_f32(picked, count));
        let mut logits = Vec::new();
        if !read.is_empty() {
            logits = step!(self.read_rows_f32(read, count));
        }
        let (mut picks, mut logits) = (picks.into_iter(), logits.into_iter());
        let outputs = wants.iter().map(|wants| match wants {
            StreamWants::Token => {
                let pick = picks.next().ok_or(RuntimeError::ForwardContract);
                pick.map(|pick| StreamOutput::Token(picked_token(pick)))
            }
            StreamWants::Nothing | StreamWants::Logits => {
                let logits = logits.next().ok_or(RuntimeError::ForwardContract);
                logits.map(|logits| wants.output(logits))
            }
        });
        outputs.collect()
    }

    /// `lm_head` of every input: one projection launch, one readback; with
    /// `Pick::Greedy`, the picks instead of the logits where the weights allow, and
    /// from the draft head the picks with their probabilities whatever its weights.
    pub(super) fn lm_head_rows(
        &mut self,
        group: WeightGroupId,
        inputs: &[&B::Allocation],
        hidden: u64,
        pick: Pick,
    ) -> Result<Picked, RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let vocabulary = match w.shape.first() {
            Some(v) => *v,
            None => return Err(RuntimeError::ForwardContract),
        };
        let grouped = grouped(w.dtype);
        // The draft head picks on the device whatever its weights; the trunk keeps host picks.
        if pick == Pick::Greedy && vocabulary > 0 && self.op >= self.plan.trunk_len() {
            let outs = if grouped {
                let outs = step!(self.lin_group_rows(inputs, &[(&w, vocabulary)], hidden));
                outs.into_iter().flatten().collect()
            } else {
                let mut outs = Vec::with_capacity(inputs.len());
                for input in inputs {
                    match self.lin(input, &w, 0, vocabulary, hidden) {
                        Ok(out) => outs.push(out),
                        Err(error) => {
                            self.recycle(&mut outs);
                            return Err(error);
                        }
                    }
                }
                outs
            };
            return self
                .top_rows_f32(outs, vocabulary as usize)
                .map(Picked::Tops);
        }
        if !grouped {
            let mut all = Vec::with_capacity(inputs.len());
            for input in inputs {
                all.push(step!(self.lm_head(group, input, hidden)));
            }
            return Ok(Picked::Logits(all));
        }
        let outs = step!(self.lin_group_rows(inputs, &[(&w, vocabulary)], hidden));
        let outs = outs.into_iter().flatten().collect();
        let vocabulary = vocabulary as usize;
        if pick == Pick::Greedy && vocabulary > 0 {
            return self.pick_rows_f32(outs, vocabulary).map(Picked::Picks);
        }
        self.read_rows_f32(outs, vocabulary).map(Picked::Logits)
    }
}
