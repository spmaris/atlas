//! Reads of the hashed table rows, their decoding and their upload.

use std::time::Instant;

use atlas_backend::{
    DeviceMemoryBackend, EngramHashTables, NumericalExecutionOperation as Phase, engram_row_indices,
};
use atlas_core::{EngramPlan, ExecutionContext, StoredDType, TensorId, TokenId};

use super::UploadedRows;
use crate::runtime::payload_readers::ReadJob;
use crate::runtime::qwen4::Reads;
use crate::runtime::{Runtime, cancel_activation_reservation, cleanup_staged_activation};
use crate::{
    DeviceActivationSpan, EngramError, PreparationMeasurements, RuntimeError,
    StagedDeviceActivation,
};

/// Values of a row that share one scale.
const SCALE_BLOCK: u64 = 32;
/// An upload takes at most this fraction of the free activation capacity.
const CAPACITY_SHARE: u64 = 4;

/// The value of an E4M3 code: four exponent bits with bias 7, three mantissa
/// bits, no infinities.
pub(super) fn decode_e4m3(code: u8) -> f32 {
    let exponent = i32::from((code >> 3) & 15);
    let mantissa = f32::from(code & 7);
    let magnitude = match (exponent, code & 7) {
        (15, 7) => f32::NAN,
        (0, _) => mantissa / 512.0,
        _ => (1.0 + mantissa / 8.0) * 2.0_f32.powi(exponent - 7),
    };
    if code & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// The value of an E8M0 code: a power of two with bias 127.
pub(super) fn decode_e8m0(code: u8) -> f32 {
    match code {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        exponent => f32::from_bits(u32::from(exponent) << 23),
    }
}

/// Appends an FP8 table row as F32. A code has three mantissa bits, so its
/// product with a power of two is exact, in BF16 as well.
fn append_row(codes: &[u8], scales: &[u8], table: &[f32; 256], out: &mut Vec<u8>) {
    for (block, scale) in codes.chunks(SCALE_BLOCK as usize).zip(scales) {
        let scale = decode_e8m0(*scale);
        for code in block {
            out.extend_from_slice(&(table[usize::from(*code)] * scale).to_le_bytes());
        }
    }
}

impl<B: DeviceMemoryBackend> Runtime<B> {
    /// Records the tokens of `positions` and queues the table reads of every
    /// Engram operation for them, the first operation's reads first. Positions
    /// whose reads are already in flight keep them.
    pub(in crate::runtime) fn start_engram_reads(
        &mut self,
        positions: &[(u64, TokenId)],
    ) -> Result<(), RuntimeError> {
        let Some(&(first, _)) = positions.first() else {
            return Ok(());
        };
        if self.engram.operations.is_empty() {
            return Ok(());
        }
        for (position, token) in positions {
            match self.engram.record(*position, *token) {
                Ok(()) => {}
                Err(error) => return Err(RuntimeError::Engram(error)),
            }
            match self.release_stale_engram_rows() {
                Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        // Rows of earlier positions have no consumer left.
        self.engram.pending.retain(|(_, at), _| *at >= first);
        for operation in self.engram.operations.clone() {
            for (position, _) in positions {
                if self.engram.holds(operation, *position) {
                    continue;
                }
                let jobs = match self.engram_jobs(operation, *position) {
                    Ok(value) => value,
                    Err(error) => return Err(error),
                };
                let reads = Reads::start(&mut self.payloads.readers, jobs);
                self.engram.pending.insert((operation, *position), reads);
            }
        }
        Ok(())
    }

    /// The reads of one position: each row in turn, followed by its scales if
    /// they are a tensor of their own.
    fn engram_jobs(&self, operation: usize, position: u64) -> Result<Vec<ReadJob>, RuntimeError> {
        let Some(plan) = self.engram_plan(operation) else {
            return Err(RuntimeError::ForwardContract);
        };
        let pad_class = match self.engram.class(TokenId::new(u64::from(plan.pad_token()))) {
            Ok(value) => value,
            Err(error) => return Err(RuntimeError::Engram(error)),
        };
        let text = usize::try_from(position)
            .ok()
            .and_then(|newest| self.engram.history.get(..=newest));
        let Some(text) = text else {
            return Err(RuntimeError::ForwardContract);
        };
        let tables = EngramHashTables {
            multipliers: plan.multipliers(),
            buckets: plan.buckets(),
            heads: plan.heads() as usize,
            pad_class,
        };
        let rows = match engram_row_indices(tables, text) {
            Ok(value) => value,
            Err(source) => return Err(Self::stream_failure(operation, Phase::Execute, source)),
        };
        let mut parts = Vec::with_capacity(2);
        for (tensor, columns) in [
            (Some(plan.table()), plan.row_width()),
            (plan.table_scale(), plan.row_width() / SCALE_BLOCK),
        ] {
            let Some(tensor) = tensor else {
                continue;
            };
            let stored = self.plan.tensor(tensor).and_then(|spec| {
                let bits = spec.stored_dtype().storage_bits(columns)?;
                Some((spec.name(), bits / 8))
            });
            match stored {
                Some((name, width)) => parts.push((name, columns, width)),
                None => return Err(RuntimeError::ForwardContract),
            }
        }
        let mut jobs = Vec::with_capacity(rows.len() * parts.len());
        for row in rows {
            for (name, columns, width) in &parts {
                // The plan checked the table size and the hash stays inside the
                // bucket ranges, which fill the table.
                jobs.push(ReadJob {
                    name: (*name).to_owned(),
                    tensor_byte_len: plan.table_rows() * width,
                    byte_offset: row * width,
                    byte_len: *width,
                    shape: vec![1, *columns],
                    buffer: None,
                    companion: None,
                });
            }
        }
        Ok(jobs)
    }

    /// Makes the rows of `execution`'s position resident, together with those
    /// of the positions after it that were started with it, in one upload.
    pub(super) fn ensure_engram_rows(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        measured: &mut PreparationMeasurements,
    ) -> Result<(), RuntimeError> {
        let position = execution.token_position().value();
        let started = self.engram.pending.contains_key(&(operation, position));
        if !started {
            return if self.engram.holds(operation, position) {
                Ok(())
            } else {
                Err(RuntimeError::Engram(EngramError::RowsNotStarted {
                    operation,
                    position,
                }))
            };
        }
        let Some(plan) = self.engram_plan(operation).cloned() else {
            return Err(RuntimeError::ForwardContract);
        };
        let position_bytes = plan.embed_dim() * 4;
        let room = self.activation_store.available_bytes() / CAPACITY_SHARE / position_bytes;
        let mut bytes = Vec::new();
        let mut count = 0;
        while count < room.max(1) {
            let Some(reads) = self.engram.pending.remove(&(operation, position + count)) else {
                break;
            };
            match self.engram_rows(operation, &plan, reads, measured, &mut bytes) {
                Ok(()) => count += 1,
                Err(error) => return Err(error),
            }
        }
        if let Some(spent) = self.engram.uploaded.remove(&operation) {
            match self.evict_activation(spent.activation) {
                Ok(_) => {}
                Err(error) => return Err(error),
            }
        }
        let shape = vec![count, plan.embed_dim()];
        match self.upload_engram_rows(operation, execution, plan.table(), shape, &bytes, measured) {
            Ok(activation) => {
                let rows = UploadedRows {
                    first: position,
                    count,
                    activation,
                };
                self.engram.uploaded.insert(operation, rows);
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// Waits for one position's reads and appends its decoded rows to `out`.
    fn engram_rows(
        &self,
        operation: usize,
        plan: &EngramPlan,
        reads: Reads,
        measured: &mut PreparationMeasurements,
        out: &mut Vec<u8>,
    ) -> Result<(), RuntimeError> {
        let Some(group) = self
            .plan
            .operations()
            .get(operation)
            .and_then(|operation| operation.required_weight_groups().next())
        else {
            return Err(RuntimeError::ForwardContract);
        };
        // The tensors a row is read from, in the order of its reads.
        let sources = [Some(plan.table()), plan.table_scale()];
        let parts = sources.iter().flatten().count();
        let count = plan.buckets().len() * parts;
        let started = Instant::now();
        let read = reads.wait(&self.payloads.checkpoint, count, |index, source| {
            RuntimeError::Checkpoint {
                group,
                tensor: sources[index % parts].unwrap_or(plan.table()),
                source,
            }
        });
        crate::observability::add_time(
            &mut measured.payload_wait_nanoseconds,
            started.elapsed().as_nanos(),
            &mut measured.measurement_saturated,
        );
        let rows = match read {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        if plan.table_scale().is_some() {
            let mut table = [0.0; 256];
            for (code, value) in (0..=u8::MAX).zip(&mut table) {
                *value = decode_e4m3(code);
            }
            for [codes, scales] in rows.as_chunks::<2>().0 {
                append_row(codes, scales, &table, out);
            }
        } else {
            // The reader has decoded these rows to F32.
            for row in &rows {
                out.extend_from_slice(row);
            }
        }
        let stored = (rows.iter().enumerate())
            .map(|(index, row)| {
                let name = sources[index % parts].and_then(|tensor| self.plan.tensor(tensor));
                let indexed =
                    name.and_then(|spec| self.payloads.checkpoint.tensor_by_name(spec.name()));
                let returned = row.len() as u64;
                indexed.map_or(returned, |tensor| tensor.stored_length(returned))
            })
            .sum();
        for total in [
            &mut measured.checkpoint_bytes_attempted,
            &mut measured.checkpoint_bytes,
        ] {
            crate::observability::add(total, stored, &mut measured.measurement_saturated);
        }
        Ok(())
    }

    pub(super) fn upload_engram_rows(
        &mut self,
        operation: usize,
        execution: ExecutionContext,
        table: TensorId,
        shape: Vec<u64>,
        bytes: &[u8],
        measured: &mut PreparationMeasurements,
    ) -> Result<atlas_core::ActivationId, RuntimeError> {
        let length = bytes.len() as u64;
        let activation = match self.reserve_activation(operation, length) {
            Ok(value) => value,
            Err(error) => return Err(error),
        };
        let mut allocation = match self.device_memory.allocate_device_bytes(length) {
            Ok(value) => value,
            Err(source) => {
                return Err(cancel_activation_reservation(
                    &mut self.activation_store,
                    activation,
                    RuntimeError::ActivationAllocation { activation, source },
                ));
            }
        };
        let copied =
            self.device_memory
                .populate_device_allocation_from_host(&mut allocation, 0, bytes);
        let mut staged = StagedDeviceActivation::new(
            activation,
            StoredDType::F32,
            shape,
            length,
            self.device_memory.device().id(),
            DeviceActivationSpan::new(0, 0, length),
        );
        staged.push_allocation(allocation, length);
        match copied {
            Ok(()) => {
                for total in [&mut measured.h2d_bytes_attempted, &mut measured.h2d_bytes] {
                    crate::observability::add(total, length, &mut measured.measurement_saturated);
                }
            }
            Err(source) => {
                tracing::error!(?table, "uploading Engram table rows failed");
                return Err(cleanup_staged_activation(
                    &mut self.activation_store,
                    &mut self.device_memory,
                    activation,
                    staged,
                    Self::stream_failure(operation, Phase::Execute, source),
                    execution,
                    operation,
                ));
            }
        }
        match self.commit_stream_activation(operation, execution, activation, staged) {
            Ok(()) => Ok(activation),
            Err(error) => Err(error),
        }
    }
}
