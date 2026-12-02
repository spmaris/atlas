use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::StoredDType;
use atlas_oracle::compressor::{CompressorWeights, pool_windows};
use atlas_oracle::config::ModelArgs;
use atlas_oracle::safetensors::{Checkpoint, TensorSpec};
use atlas_oracle::synthetic;

const RATIO: usize = 4;

fn bf16_exact(v: &[f32]) -> Vec<f32> {
    v.iter()
        .map(|x| f32::from_bits(x.to_bits() & 0xffff_0000))
        .collect()
}

fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn oracle_rows(
    head_dim: usize,
    ape: &[f32],
    kv: &[Vec<f32>],
    score: &[Vec<f32>],
    bf16_ape: bool,
) -> Vec<Vec<f32>> {
    let width = 2 * head_dim;
    let args = ok(ModelArgs::from_json_str(
        &synthetic::tiny_config_json().to_string(),
    ));
    let zeros = |n: usize| vec![0_u8; n * 4];
    let ape_spec = if bf16_ape {
        TensorSpec::new("c.ape", "BF16", vec![RATIO, width], bf16_bytes(ape))
    } else {
        TensorSpec::new("c.ape", "F32", vec![RATIO, width], bytes(ape))
    };
    let tensors = vec![
        ape_spec,
        TensorSpec::new(
            "c.wkv.weight",
            "F32",
            vec![width, args.dim],
            zeros(width * args.dim),
        ),
        TensorSpec::new(
            "c.wgate.weight",
            "F32",
            vec![width, args.dim],
            zeros(width * args.dim),
        ),
        TensorSpec::new("c.norm.weight", "F32", vec![head_dim], zeros(head_dim)),
    ];
    let dir = ok(tempfile::tempdir());
    ok(synthetic::write_checkpoint(
        dir.path(),
        &synthetic::tiny_config_json(),
        &tensors,
        1,
    ));
    let checkpoint = ok(Checkpoint::open(dir.path()));
    let weights = ok(CompressorWeights::load(
        &checkpoint,
        &args,
        "c",
        RATIO,
        head_dim,
    ));
    pool_windows(&weights, kv, score)
}

struct Planes {
    values: Vec<f32>,
    scores: Vec<f32>,
}

fn run(
    b: &mut ReferenceDeviceMemory,
    head_dim: u64,
    dtype: StoredDType,
    previous: Option<&Planes>,
    current: &Planes,
    ape: &[f32],
) -> Result<Vec<f32>, BackendError> {
    let g = OverlappedCompressorPoolGeometry::new(RATIO as u64, head_dim, dtype)?;
    let pv = previous.map(|p| {
        (
            allocation(b, &bytes(&p.values)),
            allocation(b, &bytes(&p.scores)),
        )
    });
    let va = allocation(b, &bytes(&current.values));
    let sa = allocation(b, &bytes(&current.scores));
    let ba = if dtype == StoredDType::Bf16 {
        allocation(b, &bf16_bytes(ape))
    } else {
        allocation(b, &bytes(ape))
    };
    let mut y = allocation(b, &vec![0xaa; g.output_bytes() as usize]);
    let previous = pv.as_ref().map(|(v, s)| PreviousPoolGroup {
        values: ok(DeviceAllocationView::new(v, 0, g.plane_bytes())),
        scores: ok(DeviceAllocationView::new(s, 0, g.plane_bytes())),
    });
    b.execute_overlapped_compressor_pool(
        previous,
        ok(DeviceAllocationView::new(&va, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&sa, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&ba, 0, g.bias_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.output_bytes())),
    )?;
    b.synchronize_overlapped_compressor_pool()?;
    Ok(floats(&ok(b.read_allocation_bytes(
        &y,
        0,
        g.output_bytes(),
    ))))
}

fn token_rows(flat: &[f32], width: usize) -> Vec<Vec<f32>> {
    flat.chunks_exact(width).map(<[f32]>::to_vec).collect()
}

#[test]
fn every_group_matches_the_oracle_pool_windows_bit_for_bit() {
    for (head_dim, bf16_ape) in [(8_usize, false), (8, true), (128, false), (3, false)] {
        let width = 2 * head_dim;
        let groups = 3;
        let tokens = groups * RATIO;
        let kv_flat = data(1, tokens * width);
        let score_flat = data(2, tokens * width);
        let ape_raw = data(3, RATIO * width);
        let ape = if bf16_ape {
            bf16_exact(&ape_raw)
        } else {
            ape_raw
        };
        let expected = oracle_rows(
            head_dim,
            &ape,
            &token_rows(&kv_flat, width),
            &token_rows(&score_flat, width),
            bf16_ape,
        );
        assert_eq!(expected.len(), groups);
        let dtype = if bf16_ape {
            StoredDType::Bf16
        } else {
            StoredDType::F32
        };
        let group = |j: usize| Planes {
            values: kv_flat[j * RATIO * width..(j + 1) * RATIO * width].to_vec(),
            scores: score_flat[j * RATIO * width..(j + 1) * RATIO * width].to_vec(),
        };
        for (j, want) in expected.iter().enumerate() {
            let mut b = ReferenceDeviceMemory::new();
            let previous = if j == 0 { None } else { Some(group(j - 1)) };
            let got = ok(run(
                &mut b,
                head_dim as u64,
                dtype,
                previous.as_ref(),
                &group(j),
                &ape,
            ));
            assert_bits(
                &got,
                want,
                &format!("head_dim {head_dim} bf16 {bf16_ape} group {j}"),
            );
        }
    }
}

#[test]
fn group_zero_ignores_previous_terms_and_equals_zero_value_minus_infinity_terms() {
    // With `None`, the previous half contributes exp(-inf - m) = 0 exactly, so the
    // result equals pooling the current group's four rows alone.
    let head_dim = 8_usize;
    let width = 2 * head_dim;
    let current = Planes {
        values: data(4, RATIO * width),
        scores: data(5, RATIO * width),
    };
    let ape = data(6, RATIO * width);
    let mut b = ReferenceDeviceMemory::new();
    let got = ok(run(
        &mut b,
        head_dim as u64,
        StoredDType::F32,
        None,
        &current,
        &ape,
    ));
    let mut single = Vec::new();
    for c in 0..head_dim {
        let terms: Vec<(f32, f32)> = (0..RATIO)
            .map(|r| {
                let i = r * width + head_dim + c;
                (current.values[i], current.scores[i] + ape[i])
            })
            .collect();
        let max = terms.iter().fold(f32::NEG_INFINITY, |a, t| a.max(t.1));
        let exps: Vec<f32> = terms.iter().map(|t| (t.1 - max).exp()).collect();
        let mut total = 0.0_f32;
        for e in &exps {
            total += e;
        }
        let mut pooled = 0.0_f32;
        for (t, e) in terms.iter().zip(&exps) {
            pooled += t.0 * (e / total);
        }
        single.push(pooled);
    }
    // The four `0.0 * (0.0 / total)` terms add exactly `+0.0`, so bits agree.
    assert_bits(&got, &single, "group 0");
}

#[test]
fn previous_group_changes_the_result_only_through_its_first_half_channels() {
    let head_dim = 8_usize;
    let width = 2 * head_dim;
    let current = Planes {
        values: data(7, RATIO * width),
        scores: data(8, RATIO * width),
    };
    let previous = Planes {
        values: data(9, RATIO * width),
        scores: data(10, RATIO * width),
    };
    let ape = data(11, RATIO * width);
    let mut changed = Planes {
        values: previous.values.clone(),
        scores: previous.scores.clone(),
    };
    for r in 0..RATIO {
        for c in head_dim..width {
            changed.values[r * width + c] += 100.0;
            changed.scores[r * width + c] -= 100.0;
        }
    }
    let mut b = ReferenceDeviceMemory::new();
    let a = ok(run(
        &mut b,
        head_dim as u64,
        StoredDType::F32,
        Some(&previous),
        &current,
        &ape,
    ));
    let c = ok(run(
        &mut b,
        head_dim as u64,
        StoredDType::F32,
        Some(&changed),
        &current,
        &ape,
    ));
    assert_bits(
        &a,
        &c,
        "second-half channels of the previous group are never read",
    );
}

#[test]
fn geometry_refuses_zero_overflow_and_unsupported_bias_dtype() {
    for (ratio, head_dim) in [
        (0, 8),
        (4, 0),
        (u64::MAX, 2),
        (2, u64::MAX),
        (1 << 62, 1),
        (4, 1 << 62),
    ] {
        assert!(
            OverlappedCompressorPoolGeometry::new(ratio, head_dim, StoredDType::F32).is_err(),
            "{ratio} {head_dim}"
        );
    }
    for dtype in [StoredDType::F16, StoredDType::F64, StoredDType::U8] {
        assert!(matches!(
            OverlappedCompressorPoolGeometry::new(4, 8, dtype),
            Err(BackendError::CompressorBiasDType { dtype: actual }) if actual == dtype
        ));
    }
    let g = ok(OverlappedCompressorPoolGeometry::new(
        4,
        8,
        StoredDType::Bf16,
    ));
    assert_eq!(
        (g.ratio(), g.head_dim(), g.bias_dtype()),
        (4, 8, StoredDType::Bf16)
    );
    assert_eq!(
        (g.plane_bytes(), g.bias_bytes(), g.output_bytes()),
        (256, 128, 32)
    );
}

#[test]
fn every_wrong_length_or_misaligned_operand_is_refused_before_writing() {
    let mut count = 0;
    for dtype in [StoredDType::F32, StoredDType::Bf16] {
        let g = ok(OverlappedCompressorPoolGeometry::new(2, 3, dtype));
        let bias_alignment = if dtype == StoredDType::Bf16 { 2 } else { 4 };
        for operand in 0..6 {
            for (offset, delta) in [(0_u64, 4_i64), (0, -4), (1, 0)] {
                let mut b = ReferenceDeviceMemory::new();
                let sizes = [
                    g.plane_bytes(),
                    g.plane_bytes(),
                    g.bias_bytes(),
                    g.plane_bytes(),
                    g.plane_bytes(),
                    g.output_bytes(),
                ];
                let alignments = [4, 4, bias_alignment, 4, 4, 4];
                if offset == 1 && alignments[operand] == 1 {
                    continue;
                }
                let buffers: Vec<ReferenceAllocation> = sizes
                    .iter()
                    .map(|s| allocation(&mut b, &vec![0xaa; *s as usize + 16]))
                    .collect();
                let mut guard = buffers;
                let mut y = guard.remove(5);
                let length = |i: usize| {
                    if i == operand {
                        u64::try_from(i64::try_from(sizes[i]).unwrap_or(0) + delta).unwrap_or(0)
                    } else {
                        sizes[i]
                    }
                };
                let at = |i: usize| if i == operand { offset } else { 0 };
                if operand == 5 && length(5) == 0 {
                    continue;
                }
                let before: Vec<u8> = ok(b.read_allocation_bytes(&y, 0, sizes[5] + 16));
                let result = b.execute_overlapped_compressor_pool(
                    Some(PreviousPoolGroup {
                        values: ok(DeviceAllocationView::new(&guard[3], at(3), length(3))),
                        scores: ok(DeviceAllocationView::new(&guard[4], at(4), length(4))),
                    }),
                    ok(DeviceAllocationView::new(&guard[0], at(0), length(0))),
                    ok(DeviceAllocationView::new(&guard[1], at(1), length(1))),
                    ok(DeviceAllocationView::new(&guard[2], at(2), length(2))),
                    g,
                    ok(DeviceAllocationViewMut::new(&mut y, at(5), length(5))),
                );
                assert!(
                    result.is_err(),
                    "{dtype:?} operand {operand} offset {offset} delta {delta}"
                );
                assert_eq!(
                    ok(b.read_allocation_bytes(&y, 0, sizes[5] + 16)),
                    before,
                    "{dtype:?} operand {operand}: the output is untouched"
                );
                count += 1;
            }
        }
    }
    assert_eq!(count, 36);
}

#[test]
fn every_foreign_device_operand_is_refused_before_writing() {
    let g = ok(OverlappedCompressorPoolGeometry::new(
        1,
        1,
        StoredDType::F32,
    ));
    for foreign in 0..6 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
        let mut buffers: Vec<ReferenceAllocation> = (0..6)
            .map(|i| {
                if i == foreign {
                    allocation(&mut other, &[0xaa; 8])
                } else {
                    allocation(&mut b, &[0xaa; 8])
                }
            })
            .collect();
        let mut y = buffers.remove(5);
        let result = b.execute_overlapped_compressor_pool(
            Some(PreviousPoolGroup {
                values: ok(DeviceAllocationView::new(&buffers[3], 0, 8)),
                scores: ok(DeviceAllocationView::new(&buffers[4], 0, 8)),
            }),
            ok(DeviceAllocationView::new(&buffers[0], 0, 8)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 8)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 8)),
            g,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 4)),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {foreign}: {result:?}"
        );
        assert_eq!(
            ok(b_or_other_read(&mut b, &mut other, foreign, &y)),
            vec![0xaa; 8][..4].to_vec()
        );
    }
}

fn b_or_other_read(
    b: &mut ReferenceDeviceMemory,
    other: &mut ReferenceDeviceMemory,
    foreign: usize,
    y: &ReferenceAllocation,
) -> Result<Vec<u8>, BackendError> {
    if foreign == 5 {
        other.read_allocation_bytes(y, 0, 4)
    } else {
        b.read_allocation_bytes(y, 0, 4)
    }
}

#[test]
fn injected_execute_and_synchronize_faults_surface_and_the_next_call_succeeds() {
    for operation in [
        NumericalExecutionOperation::Execute,
        NumericalExecutionOperation::Synchronize,
    ] {
        let mut b = ReferenceDeviceMemory::with_fault_plan(
            ReferenceFaultPlan::new().fail_numerical_on_call(
                NumericalPrimitive::OverlappedCompressorPool,
                operation,
                1,
            ),
        );
        let planes = Planes {
            values: data(1, 16),
            scores: data(2, 16),
        };
        let ape = data(3, 16);
        let failed = run(&mut b, 2, StoredDType::F32, None, &planes, &ape);
        assert!(failed.is_err(), "{operation:?}");
        assert!(run(&mut b, 2, StoredDType::F32, None, &planes, &ape).is_ok());
    }
}
