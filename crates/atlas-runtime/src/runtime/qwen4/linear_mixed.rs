use atlas_backend::{
    DeviceAllocationView, LinearGroupPart, MixedRoute, ModelBackend, SequentialLinearSegment,
};
use atlas_core::StoredDType;

use super::kernels::{Kernels, Site, Weight, view, view_mut};
use super::linear_group::GroupRouting;
use crate::RuntimeError;

/// The outputs of a group in member order and whether its routing ran.
type Grouped<A> = (Vec<A>, bool);

impl<B: ModelBackend> Kernels<'_, B> {
    /// The backend segments of `members` over `outs`, one output each.
    pub(super) fn linear_segments<'s>(
        &self,
        members: &'s [(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        element: u64,
        outs: &'s mut [B::Allocation],
    ) -> Result<Vec<SequentialLinearSegment<'s, B::Allocation>>, RuntimeError> {
        let mut segments = Vec::with_capacity(members.len());
        for ((w, rows), out) in members.iter().zip(outs.iter_mut()) {
            let weights = match DeviceAllocationView::new(
                w.view.allocation(),
                w.view.offset(),
                rows * cols * element,
            ) {
                Ok(v) => v,
                Err(e) => return Err(Site::Linear.err(self.op, e)),
            };
            let output = match view_mut(Site::Linear, self.op, out) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let row_scales = match w.row_scales(0, *rows) {
                Ok(v) => v,
                Err(e) => return Err(Site::Linear.err(self.op, e)),
            };
            segments.push(SequentialLinearSegment {
                weights,
                row_scales,
                output_features: *rows,
                output,
            });
        }
        Ok(segments)
    }

    /// Both dtype parts of `members` in one backend call, the router's part first when there is a
    /// routing, which runs in the call when the router's part is the first one. `None` when the
    /// backend does not run them that way: nothing launched, `routing` untouched. The outputs come
    /// back in member order.
    pub(super) fn lin_group_mixed(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        parts: &[Vec<usize>],
        routing: &mut Option<GroupRouting<'_, B::Allocation>>,
    ) -> Result<Option<Grouped<B::Allocation>>, RuntimeError> {
        let mut elements = [0_u64; 2];
        for (element, part) in elements.iter_mut().zip(parts) {
            *element = match members[part[0]].0.dtype {
                StoredDType::Bf16 => 2,
                StoredDType::F32 => 4,
                StoredDType::I8 => 1,
                _ => return Ok(None),
            };
        }
        let first = match routing {
            Some(r) if parts[1].contains(&r.router) => 1,
            _ => 0,
        };
        let mut outs: [Vec<B::Allocation>; 2] = [Vec::new(), Vec::new()];
        for (part, taken) in parts.iter().zip(outs.iter_mut()) {
            for &i in part {
                match self.take(Site::Linear, members[i].1 * 4) {
                    Ok(a) => taken.push(a),
                    Err(e) => {
                        for o in &mut outs {
                            self.recycle(o);
                        }
                        return Err(e);
                    }
                }
            }
        }
        let launched = self.lin_group_mixed_call(
            input,
            members,
            cols,
            (parts, elements, first),
            &mut outs,
            routing,
        );
        match launched {
            Ok(Some(filled)) => {
                let mut slots: Vec<Option<B::Allocation>> = members.iter().map(|_| None).collect();
                for (part, taken) in parts.iter().zip(outs) {
                    for (&i, a) in part.iter().zip(taken) {
                        slots[i] = Some(a);
                    }
                }
                Ok(Some((slots.into_iter().flatten().collect(), filled)))
            }
            other => {
                for o in &mut outs {
                    self.recycle(o);
                }
                other.map(|_| None)
            }
        }
    }

    /// The backend call of `lin_group_mixed`: `Some(routed)` when it launched.
    fn lin_group_mixed_call(
        &mut self,
        input: &B::Allocation,
        members: &[(&Weight<'_, B::Allocation>, u64)],
        cols: u64,
        (parts, elements, first): (&[Vec<usize>], [u64; 2], usize),
        outs: &mut [Vec<B::Allocation>; 2],
        routing: &mut Option<GroupRouting<'_, B::Allocation>>,
    ) -> Result<Option<bool>, RuntimeError> {
        let iv = view(Site::Linear, self.op, input)?;
        let second = 1 - first;
        let subsets: Vec<Vec<_>> = parts
            .iter()
            .map(|part| part.iter().map(|&i| members[i]).collect())
            .collect();
        let [out_0, out_1] = outs;
        let (out_first, out_second) = if first == 0 {
            (out_0, out_1)
        } else {
            (out_1, out_0)
        };
        let mut segments_first =
            self.linear_segments(&subsets[first], cols, elements[first], out_first)?;
        let mut segments_second =
            self.linear_segments(&subsets[second], cols, elements[second], out_second)?;
        let route = match routing.as_mut() {
            Some(r) if first == 0 && parts[0].contains(&r.router) => Some(MixedRoute {
                router: parts[0].iter().position(|&i| i == r.router).unwrap_or(0),
                top_k: r.top_k,
                selection: view_mut(Site::Linear, self.op, &mut *r.selection)?,
            }),
            _ => None,
        };
        let routed = route.is_some();
        let dtype = |n: usize| members[parts[n][0]].0.dtype;
        let launched = self.memory.execute_sequential_linear_group_mixed(
            iv,
            [
                LinearGroupPart {
                    segments: &mut segments_first,
                    dtype: dtype(first),
                },
                LinearGroupPart {
                    segments: &mut segments_second,
                    dtype: dtype(second),
                },
            ],
            cols,
            self.precision,
            route,
        );
        match launched {
            Ok(true) => Ok(Some(routed)),
            Ok(false) => Ok(None),
            Err(e) => Err(Site::Linear.err(self.op, e)),
        }
    }
}
