use std::collections::{BTreeMap, BTreeSet};

use crate::{StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup};

/// One expected group member: role, whole-member shape and accepted dtypes.
pub(crate) type ExpectedRole<'a> = (TensorRole, Vec<u64>, &'a [StoredDType]);

pub(crate) const FLOAT_DTYPES: &[StoredDType] = &[StoredDType::F32, StoredDType::Bf16];

/// Dense matrices that may also be stored as I8 codes with one F32 scale per
/// row, carried by a `RowScale` member of the same group.
pub(crate) const FLOAT_OR_ROW_INT8: &[StoredDType] =
    &[StoredDType::F32, StoredDType::Bf16, StoredDType::I8];

/// The scale tensor of an unpacked rank-2 I8 matrix `[rows, cols]` quantized
/// with block `[1, cols]`, when that scale is an F32 `[rows]` tensor.
pub(crate) fn row_scale_id(
    weight: &TensorSpec,
    tensors: &BTreeMap<TensorId, TensorSpec>,
) -> Option<TensorId> {
    let [rows, cols] = weight.shape() else {
        return None;
    };
    let quantization = weight.quantization()?;
    let scale_id = quantization.scale()?;
    let scale = tensors.get(&scale_id)?;
    (weight.stored_dtype() == StoredDType::I8
        && weight.packed_layout().is_none()
        && u64::from(quantization.block_size()[0]) == 1
        && u64::from(quantization.block_size()[1]) == *cols
        && scale.stored_dtype() == StoredDType::F32
        && scale.packed_layout().is_none()
        && scale.shape() == [*rows])
    .then_some(scale_id)
}

/// Whether `weight` is a row-scaled I8 matrix whose scale is a whole
/// `RowScale` member of `group`; inserts the scale in `claimed`, which must not
/// already hold it.
pub(crate) fn claim_row_scale(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
    weight: &TensorSpec,
    claimed: &mut BTreeSet<TensorId>,
) -> bool {
    match row_scale_id(weight, tensors) {
        Some(id) => {
            group
                .members()
                .any(|member| member.role() == TensorRole::RowScale && member.tensor() == id)
                && claimed.insert(id)
        }
        None => false,
    }
}

/// Whether the group's `RowScale` members are exactly the `claimed` scales.
pub(crate) fn row_scales_claimed(group: &WeightGroup, claimed: &BTreeSet<TensorId>) -> bool {
    let mut count = 0;
    for member in group
        .members()
        .filter(|member| member.role() == TensorRole::RowScale)
    {
        if !claimed.contains(&member.tensor()) {
            return false;
        }
        count += 1;
    }
    count == claimed.len()
}

/// Checks that a group holds exactly the `required` roles plus any of the
/// `optional` ones, each once, resolving to unquantized, unpacked tensors of
/// the expected shape and dtype. A member whose dtype list allows I8 may
/// instead be a row-scaled I8 matrix; the group's `RowScale` members must be
/// exactly the scales of those. The error is the offending role.
pub(crate) fn check_roles(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
    required: &[ExpectedRole<'_>],
    optional: &[ExpectedRole<'_>],
) -> Result<(), TensorRole> {
    let mut seen = BTreeSet::new();
    let mut claimed = BTreeSet::new();
    for member in group.members() {
        let role = member.role();
        if role == TensorRole::RowScale {
            continue;
        }
        let expected = match required
            .iter()
            .chain(optional.iter())
            .find(|(candidate, _, _)| *candidate == role)
        {
            Some(value) => value,
            None => return Err(role),
        };
        let spec = match member.effective_spec(tensors) {
            Some(value) => value,
            None => return Err(role),
        };
        let plain =
            if spec.stored_dtype() == StoredDType::I8 && expected.2.contains(&StoredDType::I8) {
                claim_row_scale(group, tensors, &spec, &mut claimed)
            } else {
                spec.quantization().is_none() && spec.packed_layout().is_none()
            };
        if !seen.insert(role)
            || !plain
            || spec.shape() != expected.1.as_slice()
            || !expected.2.contains(&spec.stored_dtype())
        {
            return Err(role);
        }
    }
    for (role, _, _) in required {
        if !seen.contains(role) {
            return Err(*role);
        }
    }
    if !row_scales_claimed(group, &claimed) {
        return Err(TensorRole::RowScale);
    }
    Ok(())
}
