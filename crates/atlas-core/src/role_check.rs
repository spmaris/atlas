use std::collections::{BTreeMap, BTreeSet};

use crate::{StoredDType, TensorId, TensorRole, TensorSpec, WeightGroup};

/// One expected group member: role, whole-member shape and accepted dtypes.
pub(crate) type ExpectedRole<'a> = (TensorRole, Vec<u64>, &'a [StoredDType]);

pub(crate) const FLOAT_DTYPES: &[StoredDType] = &[StoredDType::F32, StoredDType::Bf16];

/// Checks that a group holds exactly the `required` roles plus any of the
/// `optional` ones, each once, resolving to unquantized, unpacked tensors of
/// the expected shape and dtype. The error is the offending role.
pub(crate) fn check_roles(
    group: &WeightGroup,
    tensors: &BTreeMap<TensorId, TensorSpec>,
    required: &[ExpectedRole<'_>],
    optional: &[ExpectedRole<'_>],
) -> Result<(), TensorRole> {
    let mut seen = BTreeSet::new();
    for member in group.members() {
        let role = member.role();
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
        let plain = spec.quantization().is_none() && spec.packed_layout().is_none();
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
    Ok(())
}
