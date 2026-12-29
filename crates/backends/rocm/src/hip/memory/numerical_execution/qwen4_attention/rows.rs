use super::split::{NormPointers, RowRelation, runs};
use super::*;
use atlas_backend::implementer::qwen4::{
    sequence_position, validate_grouped_attention, validate_indexer_append,
};
use atlas_backend::{GroupedAttentionRow, GroupedAttentionSequenceRow, Qwen4IndexerAppendRow};

/// One token of one sequence: device pointers already advanced by their view offsets.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct AttentionRowArgument {
    pub(super) gated_query: *const c_void,
    pub(super) key: *const c_void,
    pub(super) value: *const c_void,
    pub(super) keys: *mut c_void,
    pub(super) values: *mut c_void,
    pub(super) output: *mut c_void,
    pub(super) position: u64,
}

/// One indexer key of one sequence: device pointers already advanced by their view offsets.
#[repr(C)]
struct AppendRowArgument {
    key: *const c_void,
    tail: *mut c_void,
    pooled: *mut c_void,
    position: u64,
}

// Native contract as in `crate::hip::ffi`: `uint64_t`/`float`/`uint32_t` map to the Rust
// scalars, each row struct mirrors its `#[repr(C)]` twin field for field.
unsafe extern "C" {
    fn atlas_hip_grouped_attention_rows_v1(
        rows: *const AttentionRowArgument,
        used: u32,
        norm_query: *const c_void,
        norm_query_offset: u64,
        norm_key: *const c_void,
        norm_key_offset: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        scale: f32,
        max_context: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> i32;
    fn atlas_hip_grouped_attention_sequence_v1(
        rows: *const AttentionRowArgument,
        used: u32,
        norm_query: *const c_void,
        norm_query_offset: u64,
        norm_key: *const c_void,
        norm_key_offset: u64,
        heads: u64,
        kv_heads: u64,
        head_dim: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        scale: f32,
        max_context: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> i32;
    fn atlas_hip_qwen4_indexer_append_rows_v1(
        rows: *const AppendRowArgument,
        used: u32,
        norm: *const c_void,
        norm_offset: u64,
        head_dim: u64,
        ratio: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        groups: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> i32;
    fn atlas_hip_qwen4_indexer_append_sequence_v1(
        rows: *const AppendRowArgument,
        used: u32,
        norm: *const c_void,
        norm_offset: u64,
        head_dim: u64,
        ratio: u64,
        rotary_dim: u64,
        epsilon: f32,
        rope_base: f32,
        groups: u64,
        dtype: u32,
        bf16_rounding: u32,
    ) -> i32;
}

pub(super) fn at(base: *const c_void, offset: u64) -> *const c_void {
    base.cast::<u8>().wrapping_add(offset as usize).cast()
}

pub(super) fn at_mut(base: *mut c_void, offset: u64) -> *mut c_void {
    base.cast::<u8>().wrapping_add(offset as usize).cast()
}

pub(super) fn count(used: usize, primitive: NumericalPrimitive) -> Result<u32, BackendError> {
    match u32::try_from(used) {
        Ok(used) if used > 0 => Ok(used),
        _ => Err(BackendError::NumericalGeometry {
            primitive,
            reason: NumericalGeometryFailure::SegmentCount,
        }),
    }
}

pub(super) fn attention_rows(
    memory: &mut RocmDeviceMemory,
    norms: &GroupedAttentionNorms<'_, RocmAllocation>,
    g: GroupedAttentionGeometry,
    rows: &mut [GroupedAttentionRow<'_, RocmAllocation>],
) -> Result<(), BackendError> {
    if rows.is_empty() {
        return Err(BackendError::NumericalGeometry {
            primitive: NumericalPrimitive::GroupedAttention,
            reason: NumericalGeometryFailure::SegmentCount,
        });
    }
    let mut table = Vec::with_capacity(rows.len());
    for row in rows.iter_mut() {
        validate_grouped_attention(
            memory.device.id(),
            &row.inputs,
            norms,
            &g,
            row.position,
            &row.cache,
            &row.output,
        )?;
        let offsets = (
            row.cache.keys.offset(),
            row.cache.values.offset(),
            row.output.offset(),
        );
        table.push(AttentionRowArgument {
            gated_query: at(
                source(&row.inputs.gated_query)?,
                row.inputs.gated_query.offset(),
            ),
            key: at(source(&row.inputs.key)?, row.inputs.key.offset()),
            value: at(source(&row.inputs.value)?, row.inputs.value.offset()),
            keys: at_mut(rows_destination(&mut row.cache.keys)?, offsets.0),
            values: at_mut(rows_destination(&mut row.cache.values)?, offsets.1),
            output: at_mut(destination(&mut row.output)?, offsets.2),
            position: row.position,
        });
    }
    // The fast kernels take one sequence per call; whether they serve a call depends on the
    // shape and the scratch only, so rows left over are computed exactly.
    let mut left = 0;
    for row in &table {
        // SAFETY: the row is validated above and its views stay borrowed for the call.
        let served =
            unsafe { fast::attention(memory, norms, &g, std::slice::from_ref(row), None) }?;
        if !served {
            break;
        }
        left += 1;
    }
    table.drain(..left);
    if table.is_empty() {
        return Ok(());
    }
    let (query_norm, key_norm) = (source(&norms.query)?, source(&norms.key)?);
    bind_device(memory.ordinal)?;
    let pointers = NormPointers {
        query: (query_norm, norms.query.offset()),
        key: (key_norm, norms.key.offset()),
    };
    let served = memory.split_attention_serves(&g, &table, None);
    let mut split = Vec::new();
    let mut exact = Vec::with_capacity(table.len());
    for (row, serves) in table.into_iter().zip(served) {
        if serves {
            split.push(row);
        } else {
            exact.push(row);
        }
    }
    if !exact.is_empty() {
        exact_rows(pointers, &g, &exact)?;
    }
    if !split.is_empty() {
        memory.split_attention(pointers, &g, &split, None, RowRelation::Separate)?;
    }
    Ok(())
}

/// The exact kernel over rows that `attention_rows` validated.
fn exact_rows(
    norms: NormPointers,
    g: &GroupedAttentionGeometry,
    table: &[AttentionRowArgument],
) -> Result<(), BackendError> {
    let used = count(table.len(), NumericalPrimitive::GroupedAttention)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every row is validated as the one-token call validates it, so each activation,
    // cache and output span is addressable by the bound device (caches possibly in pinned host
    // rows) with `position < max_context`; caches and
    // outputs are distinct exclusive borrows and the table outlives the call.
    let value = unsafe {
        atlas_hip_grouped_attention_rows_v1(
            table.as_ptr(),
            used,
            norms.query.0,
            norms.query.1,
            norms.key.0,
            norms.key.1,
            g.heads(),
            g.kv_heads(),
            g.head_dim(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            (g.head_dim() as f64).powf(-0.5) as f32,
            g.max_context(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn append_rows(
    memory: &mut RocmDeviceMemory,
    norm: &DeviceAllocationView<'_, RocmAllocation>,
    g: Qwen4IndexerGeometry,
    rows: &mut [Qwen4IndexerAppendRow<'_, RocmAllocation>],
) -> Result<(), BackendError> {
    let used = count(rows.len(), NumericalPrimitive::GroupedAttention)?;
    let mut table = Vec::with_capacity(rows.len());
    for row in rows.iter_mut() {
        validate_indexer_append(
            memory.device.id(),
            &row.key,
            norm,
            &g,
            row.position,
            &row.state,
        )?;
        let offsets = (row.state.tail.offset(), row.state.pooled.offset());
        table.push(AppendRowArgument {
            key: at(rows_source(&row.key)?, row.key.offset()),
            tail: at_mut(destination(&mut row.state.tail)?, offsets.0),
            pooled: at_mut(destination(&mut row.state.pooled)?, offsets.1),
            position: row.position,
        });
    }
    let norm_source = source(norm)?;
    bind_device(memory.ordinal)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every row is validated as the one-key call validates it; tails and pooled
    // keys are distinct exclusive borrows and the table outlives the call.
    let value = unsafe {
        atlas_hip_qwen4_indexer_append_rows_v1(
            table.as_ptr(),
            used,
            norm_source,
            norm.offset(),
            g.head_dim(),
            g.ratio(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            g.groups(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn attention_sequence(
    memory: &mut RocmDeviceMemory,
    norms: &GroupedAttentionNorms<'_, RocmAllocation>,
    g: GroupedAttentionGeometry,
    first: u64,
    rows: &mut [GroupedAttentionSequenceRow<'_, RocmAllocation>],
    mut cache: GroupedAttentionCache<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    let offsets = (cache.keys.offset(), cache.values.offset());
    let keys = at_mut(rows_destination(&mut cache.keys)?, offsets.0);
    let values = at_mut(rows_destination(&mut cache.values)?, offsets.1);
    let mut table = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter_mut().enumerate() {
        let position = sequence_position(first, r)?;
        validate_grouped_attention(
            memory.device.id(),
            &row.inputs,
            norms,
            &g,
            position,
            &cache,
            &row.output,
        )?;
        let output = row.output.offset();
        table.push(AttentionRowArgument {
            gated_query: at(
                source(&row.inputs.gated_query)?,
                row.inputs.gated_query.offset(),
            ),
            key: at(source(&row.inputs.key)?, row.inputs.key.offset()),
            value: at(source(&row.inputs.value)?, row.inputs.value.offset()),
            keys,
            values,
            output: at_mut(destination(&mut row.output)?, output),
            position,
        });
    }
    // SAFETY: every row is validated above against the one cache at consecutive positions, and
    // the views stay borrowed for the call.
    if unsafe { fast::attention(memory, norms, &g, &table, None) }? {
        return Ok(());
    }
    let (query_norm, key_norm) = (source(&norms.query)?, source(&norms.key)?);
    bind_device(memory.ordinal)?;
    let pointers = NormPointers {
        query: (query_norm, norms.query.offset()),
        key: (key_norm, norms.key.offset()),
    };
    // Tokens before the cut wrote their cache rows when the rest starts, as in one launch.
    for (range, serves) in runs(&memory.split_attention_serves(&g, &table, None)) {
        let part = &table[range];
        if serves {
            memory.split_attention(pointers, &g, part, None, RowRelation::Sequence)?;
        } else {
            exact_sequence(pointers, &g, part)?;
        }
    }
    Ok(())
}

/// The exact kernel over consecutive rows that `attention_sequence` validated.
fn exact_sequence(
    norms: NormPointers,
    g: &GroupedAttentionGeometry,
    table: &[AttentionRowArgument],
) -> Result<(), BackendError> {
    let used = count(table.len(), NumericalPrimitive::GroupedAttention)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every row is validated as the one-token call validates it at its own position
    // against the one cache, so each activation, cache and output span is addressable by the
    // bound device, the cache possibly in pinned host rows, with `position < max_context`; the cache and outputs are exclusive borrows, the rows'
    // positions are consecutive as the native call requires, and the table outlives the call.
    let value = unsafe {
        atlas_hip_grouped_attention_sequence_v1(
            table.as_ptr(),
            used,
            norms.query.0,
            norms.query.1,
            norms.key.0,
            norms.key.1,
            g.heads(),
            g.kv_heads(),
            g.head_dim(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            (g.head_dim() as f64).powf(-0.5) as f32,
            g.max_context(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}

pub(super) fn append_sequence(
    memory: &mut RocmDeviceMemory,
    norm: &DeviceAllocationView<'_, RocmAllocation>,
    g: Qwen4IndexerGeometry,
    first: u64,
    keys: &[DeviceAllocationView<'_, RocmAllocation>],
    mut state: Qwen4IndexerKeys<'_, RocmAllocation>,
) -> Result<(), BackendError> {
    let used = count(keys.len(), NumericalPrimitive::GroupedAttention)?;
    let offsets = (state.tail.offset(), state.pooled.offset());
    let tail = at_mut(destination(&mut state.tail)?, offsets.0);
    let pooled = at_mut(destination(&mut state.pooled)?, offsets.1);
    let mut table = Vec::with_capacity(keys.len());
    for (r, key) in keys.iter().enumerate() {
        let position = sequence_position(first, r)?;
        validate_indexer_append(memory.device.id(), key, norm, &g, position, &state)?;
        table.push(AppendRowArgument {
            key: at(rows_source(key)?, key.offset()),
            tail,
            pooled,
            position,
        });
    }
    let norm_source = source(norm)?;
    bind_device(memory.ordinal)?;
    let dtype = if g.weight_dtype() == StoredDType::F32 {
        1
    } else {
        2
    };
    // SAFETY: every key is validated as the one-key call validates it at its own position
    // against the one state, whose tail and pooled keys are exclusive borrows; the positions
    // are consecutive as the native call requires and the table outlives the call.
    let value = unsafe {
        atlas_hip_qwen4_indexer_append_sequence_v1(
            table.as_ptr(),
            used,
            norm_source,
            norm.offset(),
            g.head_dim(),
            g.ratio(),
            g.rotary_dim(),
            g.epsilon(),
            g.rope_base(),
            g.groups(),
            dtype,
            u32::from(numerical::rounds_to_bf16(g.precision())),
        )
    };
    status(Primitive::GroupedAttention, Stage::Execute, value)
}
