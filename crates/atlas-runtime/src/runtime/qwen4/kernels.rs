use atlas_backend::{
    BackendError, DeviceAllocation, DeviceAllocationView, DeviceAllocationViewMut,
    LinearExecutionOperation, ModelBackend, NumericalExecutionOperation,
};
use atlas_core::{ActivationPrecision, ModelPlan, StoredDType, TensorRole, WeightGroupId};

use super::lifecycle::need;
use super::state::Scratch;
use crate::{DeviceStore, DeviceTensorBuffer, DeviceWeightGroup, RuntimeError};

mod hyper;

macro_rules! step {
    ($e:expr) => {
        match $e {
            Ok(value) => value,
            Err(error) => return Err(error),
        }
    };
}
pub(super) use step;

macro_rules! bk {
    ($k:expr, $site:expr, $e:expr) => {
        match $e {
            Ok(value) => value,
            Err(error) => return Err($site.err($k.op, error)),
        }
    };
}
pub(super) use bk;

/// `step!` that first returns the held temporaries and the listed locals to
/// the scratch pool, so no exit path drops a taken buffer.
macro_rules! undo {
    ($k:expr, $held:ident $(+ $extra:ident)*, $e:expr) => {
        match $e {
            Ok(value) => value,
            Err(error) => {
                $($held.push($extra);)*
                $k.recycle(&mut $held);
                return Err(error);
            }
        }
    };
}
pub(super) use undo;

/// `undo!` whose success value is pushed onto the held temporaries.
macro_rules! keep {
    ($k:expr, $held:ident $(+ $extra:ident)*, $e:expr) => {{
        let value = undo!($k, $held $(+ $extra)*, $e);
        $held.push(value);
    }};
}
pub(super) use keep;

/// `bk!` counterpart of `undo!`.
macro_rules! undo_bk {
    ($k:expr, $held:ident $(+ $extra:ident)*, $site:expr, $e:expr) => {
        undo!($k, $held $(+ $extra)*, $e.map_err(|error| $site.err($k.op, error)))
    };
}
pub(super) use undo_bk;

/// Which runtime error family a backend failure is reported under.
#[derive(Clone, Copy)]
pub(super) enum Site {
    Stream,
    Attention,
    Linear,
    Expert,
    Router,
}

impl Site {
    pub(super) fn err(self, operation: usize, source: BackendError) -> RuntimeError {
        let phase = NumericalExecutionOperation::Execute;
        match self {
            Self::Stream => RuntimeError::StreamBackend {
                operation,
                phase,
                source,
            },
            Self::Attention => RuntimeError::AttentionBackend {
                operation,
                phase,
                source,
            },
            Self::Linear => RuntimeError::LinearBackend {
                operation,
                phase: LinearExecutionOperation::Execute,
                source,
            },
            Self::Expert => RuntimeError::ExpertBackend {
                operation,
                phase,
                source,
            },
            Self::Router => RuntimeError::LogitsReadback { operation, source },
        }
    }
}

pub(super) fn view<'x, A: DeviceAllocation>(
    site: Site,
    op: usize,
    a: &'x A,
) -> Result<DeviceAllocationView<'x, A>, RuntimeError> {
    match DeviceAllocationView::new(a, 0, a.byte_len()) {
        Ok(v) => Ok(v),
        Err(e) => Err(site.err(op, e)),
    }
}

pub(super) fn view_mut<'x, A: DeviceAllocation>(
    site: Site,
    op: usize,
    a: &'x mut A,
) -> Result<DeviceAllocationViewMut<'x, A>, RuntimeError> {
    let n = a.byte_len();
    match DeviceAllocationViewMut::new(a, 0, n) {
        Ok(v) => Ok(v),
        Err(e) => Err(site.err(op, e)),
    }
}

pub(super) struct Weight<'a, A: DeviceAllocation> {
    pub(super) view: DeviceAllocationView<'a, A>,
    pub(super) dtype: StoredDType,
    pub(super) shape: &'a [u64],
    /// The F32 per-row scales of an I8 matrix.
    pub(super) scales: Option<DeviceAllocationView<'a, A>>,
}

impl<'a, A: DeviceAllocation> Weight<'a, A> {
    /// The scales of rows `row0..row0 + rows`, when the matrix is I8.
    pub(super) fn row_scales(
        &self,
        row0: u64,
        rows: u64,
    ) -> Result<Option<DeviceAllocationView<'a, A>>, BackendError> {
        match &self.scales {
            Some(s) => {
                DeviceAllocationView::new(s.allocation(), s.offset() + row0 * 4, rows * 4).map(Some)
            }
            None => Ok(None),
        }
    }
}

/// One operation's kernel launches. Borrows the runtime's fields separately so
/// resident weight views and the backend can be used together.
pub(super) struct Kernels<'a, B: ModelBackend> {
    pub(super) plan: &'a ModelPlan,
    pub(super) store: &'a DeviceStore<B::Allocation>,
    pub(super) memory: &'a mut B,
    pub(super) pool: &'a mut Scratch<B::Allocation>,
    pub(super) op: usize,
    pub(super) precision: ActivationPrecision,
    /// Most rows of a prompt chunk, which the grouped experts' scratch is for.
    pub(super) prompt_chunk: u64,
}

impl<'a, B: ModelBackend> Kernels<'a, B> {
    pub(super) fn weight(
        &self,
        group: WeightGroupId,
        role: TensorRole,
    ) -> Result<Weight<'a, B::Allocation>, RuntimeError> {
        let store: &'a DeviceStore<B::Allocation> = self.store;
        let plan_group = match self.plan.weight_group(group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        let tensor = match plan_group.members().find(|m| m.role() == role) {
            Some(m) => m.tensor(),
            None => return Err(RuntimeError::ForwardContract),
        };
        let stored = match store.group(group) {
            Some(v) => v,
            None => return Err(RuntimeError::ForwardContract),
        };
        let buffer = match stored.tensor(tensor) {
            Some(v) => v,
            None => return Err(RuntimeError::ForwardContract),
        };
        let view = step!(self.span_view(stored, buffer));
        let scales = if buffer.stored_dtype() == StoredDType::I8 {
            let scale = match self
                .plan
                .tensor(tensor)
                .and_then(|spec| spec.quantization())
                .and_then(|q| q.scale())
                .and_then(|id| stored.tensor(id))
            {
                Some(v) if v.stored_dtype() == StoredDType::F32 => v,
                _ => return Err(RuntimeError::ForwardContract),
            };
            Some(step!(self.span_view(stored, scale)))
        } else {
            None
        };
        Ok(Weight {
            view,
            dtype: buffer.stored_dtype(),
            shape: buffer.shape(),
            scales,
        })
    }

    fn span_view(
        &self,
        stored: &'a DeviceWeightGroup<B::Allocation>,
        buffer: &'a DeviceTensorBuffer,
    ) -> Result<DeviceAllocationView<'a, B::Allocation>, RuntimeError> {
        let span = buffer.span();
        let owned = match stored.allocations().get(span.allocation_index()) {
            Some(v) => v,
            None => return Err(RuntimeError::ForwardContract),
        };
        match DeviceAllocationView::new(owned.allocation(), span.offset(), span.length()) {
            Ok(v) => Ok(v),
            Err(e) => Err(Site::Linear.err(self.op, e)),
        }
    }

    pub(super) fn take(&mut self, site: Site, bytes: u64) -> Result<B::Allocation, RuntimeError> {
        if let Some(a) = self.pool.free.get_mut(&bytes).and_then(Vec::pop) {
            return Ok(a);
        }
        match self.memory.allocate_device_bytes(bytes) {
            Ok(a) => Ok(a),
            Err(e) => Err(site.err(self.op, e)),
        }
    }

    pub(super) fn put(&mut self, a: B::Allocation) {
        self.pool.put(a);
    }

    /// Returns every held temporary to the pool.
    pub(super) fn recycle(&mut self, held: &mut Vec<B::Allocation>) {
        for a in held.drain(..) {
            self.pool.put(a);
        }
    }

    pub(super) fn upload(
        &mut self,
        site: Site,
        bytes: &[u8],
    ) -> Result<B::Allocation, RuntimeError> {
        let mut a = step!(self.take(site, bytes.len() as u64));
        let mut held = Vec::new();
        undo_bk!(
            self,
            held + a,
            site,
            self.memory
                .populate_device_allocation_from_host(&mut a, 0, bytes)
        );
        Ok(a)
    }

    pub(super) fn zeros(&mut self, site: Site, bytes: u64) -> Result<B::Allocation, RuntimeError> {
        let zero = vec![0_u8; bytes as usize];
        self.upload(site, &zero)
    }

    /// `rb(W[row0..row0 + rows] @ x)` as a sequential F32 chain.
    pub(super) fn lin(
        &mut self,
        input: &B::Allocation,
        w: &Weight<'_, B::Allocation>,
        row0: u64,
        rows: u64,
        cols: u64,
    ) -> Result<B::Allocation, RuntimeError> {
        let element = match w.dtype {
            StoredDType::Bf16 => 2_u64,
            StoredDType::F32 => 4_u64,
            StoredDType::I8 if w.scales.is_some() => 1_u64,
            _ => return Err(RuntimeError::ForwardContract),
        };
        let mut out = step!(self.take(Site::Linear, rows * 4));
        let mut held = Vec::new();
        let iv = undo!(self, held + out, view(Site::Linear, self.op, input));
        let wv = undo_bk!(
            self,
            held + out,
            Site::Linear,
            DeviceAllocationView::new(
                w.view.allocation(),
                w.view.offset() + row0 * cols * element,
                rows * cols * element
            )
        );
        let sv = undo_bk!(self, held + out, Site::Linear, w.row_scales(row0, rows));
        let ov = undo!(self, held + out, view_mut(Site::Linear, self.op, &mut out));
        undo_bk!(
            self,
            held + out,
            Site::Linear,
            self.memory.execute_sequential_linear(
                iv,
                wv,
                sv,
                cols,
                rows,
                w.dtype,
                self.precision,
                ov
            )
        );
        Ok(out)
    }

    /// A zeroed host buffer of `count` F32 values.
    pub(super) fn host_f32(&self, count: usize) -> Result<Vec<f32>, RuntimeError> {
        let mut host: Vec<f32> = Vec::new();
        match host.try_reserve_exact(count) {
            Ok(()) => host.resize(count, 0.0),
            Err(source) => return Err(RuntimeError::LogitsHostAllocation { source }),
        }
        Ok(host)
    }

    /// Host copy of the first `count` F32 values of `a`, after a device wait.
    pub(super) fn read_f32(
        &mut self,
        a: &B::Allocation,
        count: usize,
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut host = step!(self.host_f32(count));
        bk!(self, Site::Router, self.memory.wait());
        let v = bk!(
            self,
            Site::Router,
            DeviceAllocationView::new(a, 0, count as u64 * 4)
        );
        bk!(self, Site::Router, self.memory.read_f32_slice(v, &mut host));
        Ok(host)
    }

    /// The embedding row repeated into every stream of a new bundle.
    pub(super) fn embed(
        &mut self,
        row: &[u8],
        hidden: u64,
        streams: u64,
        dtype: StoredDType,
    ) -> Result<B::Allocation, RuntimeError> {
        let row_alloc = step!(self.upload(Site::Stream, row));
        let mut held = vec![row_alloc];
        let mut bundle = undo!(self, held, self.take(Site::Stream, streams * hidden * 4));
        for s in 0..streams {
            let rv = undo!(self, held + bundle, view(Site::Stream, self.op, &held[0]));
            let ov = undo_bk!(
                self,
                held + bundle,
                Site::Stream,
                DeviceAllocationViewMut::new(&mut bundle, s * hidden * 4, hidden * 4)
            );
            undo_bk!(
                self,
                held + bundle,
                Site::Stream,
                self.memory.execute_embedding_to_f32(
                    rv,
                    &[1, hidden],
                    dtype,
                    atlas_core::TokenId::new(0),
                    ov
                )
            );
        }
        self.recycle(&mut held);
        Ok(bundle)
    }

    /// `embed` of `count` rows held back to back in `rows`, with one upload
    /// into a staging buffer of `capacity` rows and one conversion for all.
    pub(super) fn embed_rows(
        &mut self,
        rows: &[u8],
        (count, capacity): (usize, usize),
        hidden: u64,
        streams: u64,
        dtype: StoredDType,
    ) -> Result<Vec<B::Allocation>, RuntimeError> {
        if count == 0 || count > capacity {
            return Err(RuntimeError::ForwardContract);
        }
        let row_bytes = rows.len() as u64 / count as u64;
        let staging = step!(self.take(Site::Stream, capacity as u64 * row_bytes));
        let mut held = vec![staging];
        undo_bk!(
            self,
            held,
            Site::Stream,
            self.memory
                .populate_device_allocation_from_host(&mut held[0], 0, rows)
        );
        let mut bundles = Vec::with_capacity(count);
        for _ in 0..count {
            match self.take(Site::Stream, streams * hidden * 4) {
                Ok(bundle) => bundles.push(bundle),
                Err(error) => {
                    self.recycle(&mut bundles);
                    self.recycle(&mut held);
                    return Err(error);
                }
            }
        }
        let converted =
            self.convert_rows(&held[0], rows.len(), hidden, streams, dtype, &mut bundles);
        self.recycle(&mut held);
        match converted {
            Ok(()) => Ok(bundles),
            Err(error) => {
                self.recycle(&mut bundles);
                Err(error)
            }
        }
    }

    fn convert_rows(
        &mut self,
        staging: &B::Allocation,
        bytes: usize,
        hidden: u64,
        streams: u64,
        dtype: StoredDType,
        bundles: &mut [B::Allocation],
    ) -> Result<(), RuntimeError> {
        let rows = bk!(
            self,
            Site::Stream,
            DeviceAllocationView::new(staging, 0, bytes as u64)
        );
        let mut outputs = Vec::with_capacity(bundles.len());
        for bundle in bundles.iter_mut() {
            outputs.push(step!(view_mut(Site::Stream, self.op, bundle)));
        }
        bk!(
            self,
            Site::Stream,
            self.memory
                .execute_embedding_to_f32_rows(rows, hidden, dtype, streams, &mut outputs)
        );
        Ok(())
    }

    pub(super) fn lm_head(
        &mut self,
        group: WeightGroupId,
        x: &B::Allocation,
        hidden: u64,
    ) -> Result<Vec<f32>, RuntimeError> {
        let w = step!(self.weight(group, TensorRole::Weight));
        let vocabulary = match w.shape.first() {
            Some(v) => *v,
            None => return Err(RuntimeError::ForwardContract),
        };
        let out = step!(self.lin(x, &w, 0, vocabulary, hidden));
        // Queued behind the projection, not issued after a device wait: see `QUEUED_COPY_BYTES`
        // in the ROCm backend.
        need(step!(self.read_rows_f32(vec![out], vocabulary as usize)).pop())
    }
}
