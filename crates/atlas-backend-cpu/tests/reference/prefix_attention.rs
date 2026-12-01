use crate::support::*;
use atlas_backend::*;
use atlas_backend_cpu::*;

fn host_reference(
    heads: usize,
    dim: usize,
    keys: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Vec<f32> {
    let row = heads * dim;
    let mut out = vec![0.0_f32; row];
    for h in 0..heads {
        let mut scores = Vec::new();
        for j in 0..keys {
            let mut sum = 0.0_f32;
            for c in 0..dim {
                sum += q[h * dim + c] * k[j * row + h * dim + c];
            }
            scores.push(sum / (dim as f32).sqrt());
        }
        let max = scores
            .iter()
            .copied()
            .fold(scores[0], |m, s| if s > m { s } else { m });
        let p: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let denominator = p[1..].iter().fold(p[0], |d, x| d + x);
        for c in 0..dim {
            let mut y = (p[0] / denominator) * v[h * dim + c];
            for j in 1..keys {
                y += (p[j] / denominator) * v[j * row + h * dim + c];
            }
            out[h * dim + c] = y;
        }
    }
    out
}

fn values(seed: u32, count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(seed.wrapping_mul(40_503));
            ((x >> 8) % 2001) as f32 / 500.0 - 2.0
        })
        .collect()
}

fn run(
    b: &mut ReferenceDeviceMemory,
    heads: u64,
    dim: u64,
    keys: u64,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> Result<Vec<u8>, BackendError> {
    let g = PrefixAttentionGeometry::new(heads, dim, keys)?;
    let qa = allocation(b, &bytes(q));
    let ka = allocation(b, &bytes(k));
    let va = allocation(b, &bytes(v));
    let mut y = allocation(b, &vec![0xaa; q.len() * 4]);
    b.execute_prefix_attention(
        ok(DeviceAllocationView::new(&qa, 0, g.query_bytes())),
        ok(DeviceAllocationView::new(&ka, 0, g.plane_bytes())),
        ok(DeviceAllocationView::new(&va, 0, g.plane_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(&mut y, 0, g.query_bytes())),
    )?;
    b.synchronize_prefix_attention()?;
    Ok(ok(b.read_allocation_bytes(&y, 0, g.query_bytes())))
}

#[test]
fn matches_the_independent_reference_for_one_two_and_several_keys() {
    let mut covered = 0;
    for (heads, dim, keys) in [(2_usize, 2_usize, 1_usize), (2, 2, 2), (3, 4, 5), (1, 3, 9)] {
        let row = heads * dim;
        let (q, k, v) = (values(1, row), values(2, row * keys), values(3, row * keys));
        let mut b = ReferenceDeviceMemory::new();
        let got = ok(run(
            &mut b,
            heads as u64,
            dim as u64,
            keys as u64,
            &q,
            &k,
            &v,
        ));
        assert_eq!(got, bytes(&host_reference(heads, dim, keys, &q, &k, &v)));
        covered += 1;
    }
    assert_eq!(covered, 4);
}

#[test]
fn later_keys_change_the_result() {
    let mut b = ReferenceDeviceMemory::new();
    let (q, k, v) = (values(1, 4), values(2, 12), values(3, 12));
    let one = ok(run(&mut b, 2, 2, 1, &q, &k[..4], &v[..4]));
    let three = ok(run(&mut b, 2, 2, 3, &q, &k, &v));
    assert_ne!(one, three);
}

#[test]
fn one_key_is_bit_identical_to_single_token_attention() {
    let cases: [([f32; 4], [f32; 4], [f32; 4]); 4] = [
        ([1., 2., -1., 3.], [3., -2., 1., 5.], [-0.0, 8., -0.0, 10.]),
        (
            [1., 2., -1., 3.],
            [3., -2., 1., 5.],
            [1e-40, -1e-45, 3e-39, -0.0],
        ),
        (
            [1., 2., -1., 3.],
            [3., -2., 1., 5.],
            [3e38, -3e38, 1e30, -7e37],
        ),
        (
            [1e15, -2e15, 5e14, 3e15],
            [2e15, 1e15, -4e14, 1e15],
            [0.5, -0.0, 7., 1e-42],
        ),
    ];
    for (q, k, v) in cases {
        let mut b = ReferenceDeviceMemory::new();
        let prefix = ok(run(&mut b, 2, 2, 1, &q, &k, &v));
        let (qa, ka, va) = (
            allocation(&mut b, &bytes(&q)),
            allocation(&mut b, &bytes(&k)),
            allocation(&mut b, &bytes(&v)),
        );
        let mut y = allocation(&mut b, &[0; 16]);
        ok(b.execute_single_token_attention(
            ok(DeviceAllocationView::new(&qa, 0, 16)),
            ok(DeviceAllocationView::new(&ka, 0, 16)),
            ok(DeviceAllocationView::new(&va, 0, 16)),
            2,
            2,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
        ));
        ok(b.synchronize_attention());
        assert_eq!(prefix, ok(b.read_allocation_bytes(&y, 0, 16)));
    }
}

#[test]
fn negative_zero_survives_as_the_first_term() {
    let mut b = ReferenceDeviceMemory::new();
    let got = ok(run(&mut b, 1, 2, 1, &[1., 1.], &[1., 1.], &[-0.0, -0.0]));
    assert_eq!(got, bytes(&[-0.0, -0.0]));
}

#[test]
fn geometry_refuses_zero_and_overflowing_shapes() {
    for (heads, dim, keys) in [
        (0, 2, 1),
        (2, 0, 1),
        (2, 2, 0),
        (u64::MAX, 2, 1),
        (1 << 62, 1, 1),
        (1 << 61, 1, 2),
        (2, 2, u64::MAX),
    ] {
        assert!(
            PrefixAttentionGeometry::new(heads, dim, keys).is_err(),
            "{heads} {dim} {keys}"
        );
    }
    let g = ok(PrefixAttentionGeometry::new(2, 3, 4));
    assert_eq!((g.heads(), g.head_dimension(), g.keys()), (2, 3, 4));
    assert_eq!((g.query_bytes(), g.plane_bytes()), (24, 96));
}

#[test]
fn every_wrong_length_or_misaligned_operand_is_refused_before_writing() {
    let g = ok(PrefixAttentionGeometry::new(2, 2, 3));
    let mut count = 0;
    for operand in 0..4 {
        for misaligned in [false, true] {
            let mut b = ReferenceDeviceMemory::new();
            let qa = allocation(&mut b, &[0; 64]);
            let ka = allocation(&mut b, &[0; 64]);
            let va = allocation(&mut b, &[0; 64]);
            let mut y = allocation(&mut b, &[0xaa; 64]);
            let (query, keys, plane) = (g.query_bytes(), g.plane_bytes(), g.plane_bytes());
            let pick = |index: u64, length: u64| {
                if index != operand {
                    (0, length)
                } else if misaligned {
                    (1, length)
                } else {
                    (0, length - 4)
                }
            };
            let (qo, ql) = pick(0, query);
            let (ko, kl) = pick(1, keys);
            let (vo, vl) = pick(2, plane);
            let (yo, yl) = pick(3, query);
            let result = b.execute_prefix_attention(
                ok(DeviceAllocationView::new(&qa, qo, ql)),
                ok(DeviceAllocationView::new(&ka, ko, kl)),
                ok(DeviceAllocationView::new(&va, vo, vl)),
                g,
                ok(DeviceAllocationViewMut::new(&mut y, yo, yl)),
            );
            assert!(result.is_err(), "operand {operand} misaligned {misaligned}");
            assert_eq!(ok(b.read_allocation_bytes(&y, 0, 64)), [0xaa; 64]);
            count += 1;
        }
    }
    assert_eq!(count, 8);
}

#[test]
fn every_foreign_device_operand_is_refused_before_writing() {
    let g = ok(PrefixAttentionGeometry::new(2, 2, 1));
    for foreign in 0..4 {
        let mut b = ReferenceDeviceMemory::new();
        let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 256);
        let mut buffers: Vec<ReferenceAllocation> = (0..4)
            .map(|i| {
                if i == foreign {
                    allocation(&mut other, &[0xaa; 16])
                } else {
                    allocation(&mut b, &[0xaa; 16])
                }
            })
            .collect();
        let mut y = buffers.remove(3);
        let result = b.execute_prefix_attention(
            ok(DeviceAllocationView::new(&buffers[0], 0, 16)),
            ok(DeviceAllocationView::new(&buffers[1], 0, 16)),
            ok(DeviceAllocationView::new(&buffers[2], 0, 16)),
            g,
            ok(DeviceAllocationViewMut::new(&mut y, 0, 16)),
        );
        assert!(
            matches!(result, Err(BackendError::AllocationDeviceMismatch { .. })),
            "operand {foreign}: {result:?}"
        );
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
                NumericalPrimitive::PrefixAttention,
                operation,
                1,
            ),
        );
        let (q, k, v) = (values(1, 4), values(2, 8), values(3, 8));
        let failed = run(&mut b, 2, 2, 2, &q, &k, &v);
        assert!(failed.is_err(), "{operation:?}");
        let next = ok(run(&mut b, 2, 2, 2, &q, &k, &v));
        assert_eq!(next, bytes(&host_reference(2, 2, 2, &q, &k, &v)));
    }
}
