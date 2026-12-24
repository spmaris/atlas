use super::indexer_query::indexer_query_of;
use super::projection::stored_projection;
use super::*;

impl<B: DeviceMemoryBackend> Runtime<B> {
    pub(super) fn validate_latent_attention(
        &self,
        operation: usize,
        input: OperationInput,
    ) -> Result<CheckedLatentAttention, RuntimeError> {
        match self.refuse_unsupported_operation(operation) {
            Ok(()) => {}
            Err(error) => return Err(error),
        }
        let op = match self.plan.operations().get(operation) {
            Some(v) => v,
            None => {
                return Err(RuntimeError::Scheduler(
                    crate::SchedulerError::UnknownOperation {
                        operation_index: operation,
                    },
                ));
            }
        };
        let plan = match (op.kind(), op.attention()) {
            (OperationKind::Attention { .. }, Some(AttentionPlan::LatentSink(v))) => v,
            _ => return Err(contract(operation)),
        };
        let execution = input.execution();
        let position = execution.token_position().value();
        // Later positions read this layer's earlier key rows from its cache, which
        // only a window-only layer has.
        let cached = matches!(input, OperationInput::ActivationWithKvCache { .. });
        // A compressor-only layer keeps its window, pre-pool and compressed rows in a
        // cache set, and any other layer refuses a set before any side effect.
        let cache_set = matches!(input, OperationInput::ActivationWithKvCaches { .. });
        if cache_set && plan.compressor_only().is_none() && plan.indexed_compressor().is_none() {
            return Err(kv_error(KvAttentionError::CacheSetUnsupported {
                operation,
            }));
        }
        // The plan constructor guarantees the compressor's head dimension equals
        // the layer's, so only the coefficient can differ.
        if let (true, Some((_, geometry))) = (cache_set, plan.compressor_only())
            && geometry.coefficient() != 1
        {
            return Err(kv_error(KvAttentionError::CompressorGeometryUnsupported {
                operation,
                coefficient: geometry.coefficient(),
            }));
        }
        if position > 0 && !((plan.is_window_only() && cached) || cache_set) {
            return Err(RuntimeError::PositionRequiresSequenceState {
                operation,
                position,
            });
        }
        if cached && !plan.is_window_only() {
            return Err(kv_error(KvAttentionError::LatentUnsupported { operation }));
        }
        let activation = match input {
            OperationInput::Activation { activation, .. }
            | OperationInput::ActivationWithKvCache { activation, .. }
            | OperationInput::ActivationWithKvCaches { activation, .. } => activation,
            _ => return Err(contract(operation)),
        };
        let mut groups = op.required_weight_groups();
        let group = match groups.next() {
            Some(v) if groups.next().is_none() && op.routed_weight_groups().is_none() => v,
            _ => return Err(contract(operation)),
        };
        let expected = match self.weights.expected_groups.get(&group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let state = match self.weights.residency.state(group) {
            Some(v) => v,
            None => return Err(RuntimeError::UnknownWeightGroup { group }),
        };
        if state.device() != TierState::Resident {
            return Err(RuntimeError::DeviceStateNotReady {
                group,
                device: state.device(),
            });
        }
        match self.weights.device_store.validate_complete_group(
            group,
            &expected.tensor_ids,
            expected.byte_len,
        ) {
            Ok(()) => {}
            Err(source) => {
                return Err(RuntimeError::DeviceStoreContentsMismatch {
                    group,
                    device: state.device(),
                    source,
                });
            }
        }
        let stored = match self.weights.device_store.group(group) {
            Some(v) => v,
            None => return Err(contract(operation)),
        };
        let device = self.device_memory.device().id();
        let geometry_error =
            |e: BackendError| backend(operation, NumericalExecutionOperation::Execute, e);
        let locate = |role: TensorRole, bytes: u64| -> Result<Located, RuntimeError> {
            let t = match expected.tensors.iter().find(|t| t.role == role) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            let s = match stored.tensor(t.id) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            if s.role() != role
                || s.shape() != t.shape
                || s.stored_dtype() != t.stored_dtype
                || s.byte_len() != t.byte_len
                || t.byte_len != bytes
                || s.device_id() != device
            {
                return Err(contract(operation));
            }
            Ok(Located {
                id: t.id,
                dtype: t.stored_dtype,
            })
        };
        let float_width = |role: TensorRole, features: u64| -> Result<Located, RuntimeError> {
            let width = match expected.tensors.iter().find(|t| t.role == role) {
                Some(t) if t.stored_dtype == StoredDType::Bf16 => 2,
                Some(t) if t.stored_dtype == StoredDType::F32 => 4,
                _ => return Err(contract(operation)),
            };
            match features.checked_mul(width) {
                Some(bytes) => locate(role, bytes),
                None => Err(contract(operation)),
            }
        };
        // The operand of a matrix-vector product, which may be stored in blocks.
        let matrix = |role: TensorRole, elements: u64| -> Result<Located, RuntimeError> {
            let bits = match expected.tensors.iter().find(|t| t.role == role) {
                Some(t) if t.stored_dtype.is_lone_matrix() => t.stored_dtype.storage_bits(elements),
                _ => None,
            };
            match bits {
                Some(bits) => locate(role, bits / 8),
                None => Err(contract(operation)),
            }
        };
        let fp8 = |weight: TensorRole,
                   scale: TensorRole,
                   in_features: u64,
                   out_features: u64,
                   calls: u64|
         -> Result<Projection, RuntimeError> {
            let call = match BlockScaledFp8Geometry::new(in_features, out_features / calls) {
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
            let has_scale = expected.tensors.iter().any(|t| t.role == scale);
            stored_projection(
                (weight, has_scale.then_some(scale)),
                (call, calls),
                (&locate, &matrix),
                operation,
            )
        };
        let hidden = plan.hidden_size();
        let query = plan.query_width();
        let groups_count = plan.output_groups();
        // Grouped output-down rows align with scale rows only when the rank is
        // a whole number of 128-wide blocks. The plan guarantees it; the runtime
        // refuses to rely on that silently.
        if !plan.output_rank().is_multiple_of(128) {
            return Err(contract(operation));
        }
        let query_down = match fp8(
            TensorRole::QueryDownWeight,
            TensorRole::QueryDownScale,
            hidden,
            plan.query_rank(),
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let query_up = match fp8(
            TensorRole::QueryUpWeight,
            TensorRole::QueryUpScale,
            plan.query_rank(),
            query,
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value = match fp8(
            TensorRole::KeyValueWeight,
            TensorRole::KeyValueScale,
            hidden,
            plan.head_dimension(),
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_down = match fp8(
            TensorRole::OutputDownWeight,
            TensorRole::OutputDownScale,
            plan.group_width(),
            plan.latent_width(),
            groups_count,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_up = match fp8(
            TensorRole::OutputUpWeight,
            TensorRole::OutputUpScale,
            plan.latent_width(),
            hidden,
            1,
        ) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let query_norm = match float_width(TensorRole::QueryNormalization, plan.query_rank()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value_norm =
            match float_width(TensorRole::KeyValueNormalization, plan.head_dimension()) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
        let sink = match float_width(TensorRole::AttentionSink, plan.heads()) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let qat = QatMode::from_plan(&self.plan);
        let rounds = qat.is_some_and(|mode| mode.bf16);
        let head_norm =
            match UnweightedRmsGeometry::new(plan.heads(), plan.head_dimension(), plan.epsilon()) {
                Ok(v) if rounds => v.with_bf16_rounding(),
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
        let yarn = match plan.rope().yarn() {
            Some(y) => match YarnParameters::new(
                y.factor(),
                y.original_sequence_length(),
                y.beta_fast(),
                y.beta_slow(),
            ) {
                Ok(v) => Some(v),
                Err(e) => return Err(geometry_error(e)),
            },
            None => None,
        };
        let rotary_wide = |head_dim: u64,
                           rows: u64,
                           inverse: bool,
                           at: u64|
         -> Result<TailRotaryGeometry, RuntimeError> {
            match TailRotaryGeometry::new(
                rows,
                head_dim,
                plan.rotary_dimensions(),
                plan.rope().base(),
                yarn,
                at,
                inverse,
            ) {
                Ok(v) => Ok(v),
                Err(e) => Err(geometry_error(e)),
            }
        };
        let rotary = |rows: u64, inverse: bool, at: u64| {
            rotary_wide(plan.head_dimension(), rows, inverse, at)
        };
        let query_rotary = match rotary(plan.heads(), false, position) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let key_value_rotary = match rotary(1, false, position) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let output_rotary = match rotary(plan.heads(), true, position) {
            Ok(v) => v,
            Err(e) => return Err(e),
        };
        let rows = match position.checked_add(1) {
            Some(rows) => rows,
            None => return Err(contract(operation)),
        };
        let mut keys = rows.min(plan.window());
        let compressor_of = |ratio: u64,
                             geometry: CompressorGeometry,
                             roles: [TensorRole; 4],
                             keys: u64|
         -> Result<CheckedCompressor, RuntimeError> {
            let row = geometry.head_dim();
            let width = match row.checked_mul(u64::from(geometry.coefficient())) {
                Some(v) => v,
                None => return Err(contract(operation)),
            };
            if ratio == 0 {
                return Err(contract(operation));
            }
            let (elements, projection) = match (ratio.checked_mul(width), width.checked_mul(hidden))
            {
                (Some(e), Some(p)) => (e, p),
                _ => return Err(contract(operation)),
            };
            let bias = match float_width(roles[0], elements) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let key_value = match matrix(roles[1], projection) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let gate = match matrix(roles[2], projection) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let norm = match float_width(roles[3], row) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            let pool = if geometry.coefficient() == 1 {
                match CompressorPoolGeometry::new(ratio, width, bias.dtype) {
                    Ok(v) => Pool::Plain(v),
                    Err(e) => return Err(geometry_error(e)),
                }
            } else {
                match OverlappedCompressorPoolGeometry::new(ratio, row, bias.dtype) {
                    Ok(v) => Pool::Overlapped(v),
                    Err(e) => return Err(geometry_error(e)),
                }
            };
            // A completed group's row is rotated at the position of its first token.
            let rotary = match rotary_wide(row, 1, false, rows.saturating_sub(ratio)) {
                Ok(v) => v,
                Err(e) => return Err(e),
            };
            Ok(CheckedCompressor {
                width,
                row,
                bias,
                key_value,
                gate,
                norm,
                pool,
                rotary,
                keys,
            })
        };
        let main_roles = [
            TensorRole::CompressorPositionBias,
            TensorRole::CompressorKeyValueWeight,
            TensorRole::CompressorGateWeight,
            TensorRole::CompressorNormalization,
        ];
        let (compressor, indexer) =
            match (cache_set, plan.compressor_only(), plan.indexed_compressor()) {
                (true, Some((ratio, geometry)), _) => {
                    let ratio = u64::from(ratio);
                    if geometry.coefficient() != 1 || geometry.head_dim() != plan.head_dimension() {
                        return Err(contract(operation));
                    }
                    keys = match keys.checked_add(rows / ratio.max(1)) {
                        Some(v) => v,
                        None => return Err(contract(operation)),
                    };
                    match compressor_of(ratio, geometry, main_roles, keys) {
                        Ok(v) => (Some(v), None),
                        Err(e) => return Err(e),
                    }
                }
                (true, None, Some((ratio, geometry, index))) => {
                    let ratio = u64::from(ratio);
                    if geometry.coefficient() != 2
                        || index.compressor().coefficient() != 2
                        || geometry.head_dim() != plan.head_dimension()
                    {
                        return Err(contract(operation));
                    }
                    let inner = match compressor_of(
                        ratio,
                        index.compressor(),
                        [
                            TensorRole::IndexerCompressorPositionBias,
                            TensorRole::IndexerCompressorKeyValueWeight,
                            TensorRole::IndexerCompressorGateWeight,
                            TensorRole::IndexerCompressorNormalization,
                        ],
                        0,
                    ) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    let numerics = if qat.is_some() {
                        IndexerNumerics::UpstreamQat
                    } else {
                        IndexerNumerics::F32
                    };
                    let hadamard = match HadamardFp4Geometry::new(1, inner.row, numerics) {
                        Ok(v) => v,
                        Err(e) => return Err(geometry_error(e)),
                    };
                    let query = match indexer_query_of(
                        (operation, plan, index, numerics),
                        (&fp8, &matrix, &rotary_wide, &geometry_error),
                        position,
                    ) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    keys = keys.saturating_add((rows / ratio).min(query.top_k));
                    let main = match compressor_of(ratio, geometry, main_roles, keys) {
                        Ok(v) => v,
                        Err(e) => return Err(e),
                    };
                    (
                        Some(main),
                        Some(CheckedIndexer {
                            compressor: inner,
                            hadamard,
                            query,
                        }),
                    )
                }
                _ => (None, None),
            };
        let attention =
            match SinkAttentionGeometry::new(plan.heads(), plan.head_dimension(), keys, sink.dtype)
            {
                Ok(v) if rounds => v.with_bf16_rounding(),
                Ok(v) => v,
                Err(e) => return Err(geometry_error(e)),
            };
        // The reference fake-quantizes the non-RoPE features of the key/value row.
        let kv_fake = match qat {
            Some(mode) => match KvFakeQuantizationGeometry::new(
                plan.head_dimension() - plan.rotary_dimensions(),
                mode.kv_block,
            ) {
                Ok(v) => Some(v),
                Err(e) => return Err(geometry_error(e)),
            },
            None => None,
        };
        match row_span(
            &self.activation_store,
            activation,
            hidden,
            device,
            operation,
        ) {
            Ok(_) => {}
            Err(e) => return Err(e),
        }
        Ok(CheckedLatentAttention {
            input: activation,
            group,
            plan,
            query_down,
            query_up,
            key_value,
            output_down,
            output_up,
            query_norm,
            key_value_norm,
            sink,
            head_norm,
            query_rotary,
            key_value_rotary,
            output_rotary,
            attention,
            qat,
            kv_fake,
            compressor,
            indexer,
        })
    }
}
