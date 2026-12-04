use atlas_testkit::backend::hyper_connection as support;

use atlas_backend::*;
use atlas_backend_cpu::*;
use support::*;

fn cpu() -> ReferenceDeviceMemory {
    ReferenceDeviceMemory::new()
}

#[test]
fn zero_weights_give_analytic_pre_coefficients_and_mixed_row() {
    let f = zero_weight_fixture();
    let (y, c) = evaluate_pre(&mut cpu(), &f);
    let pre = 0.5_f32 + 1e-6;
    let literal = vec![
        0.0_f32 + pre * 1.0 + pre * 3.0,
        0.0_f32 + pre * 2.0 + pre * 5.0,
    ];
    same_bits(&y, &literal, "mixed");
    assert_eq!(c.len(), 8, "pre[2], post[2], comb[2][2]");
    assert_eq!(&c[..2], &[pre, pre]);
    assert_eq!(&c[2..4], &[1.0, 1.0]);
    for value in &c[4..] {
        assert!((value - 0.5).abs() < 1e-5, "{value}");
    }
    assert_eq!(c[4].to_bits(), c[7].to_bits());
    assert_eq!(c[5].to_bits(), c[6].to_bits());
}

#[test]
fn hc_post_matches_a_literal_hand_computed_fixture() {
    let mut f = zero_weight_fixture();
    f.sublayer = vec![3.0, 5.0];
    f.x = vec![1.0, 2.0, 10.0, 20.0];
    let coefficients = [7.0, 9.0, 1.0, 2.0, 0.5, 0.25, 0.25, 0.5];
    let out = evaluate_post(&mut cpu(), &f, &coefficients);
    assert_eq!(out, vec![6.0, 11.0, 11.25, 20.5]);
}

#[test]
fn hc_head_zero_weights_are_the_analytic_ordered_sum() {
    let f = zero_weight_fixture();
    let out = evaluate_head(&mut cpu(), &f);
    let pre = 0.5_f32 + 1e-6;
    same_bits(
        &out,
        &[
            0.0_f32 + pre * 1.0 + pre * 3.0,
            0.0_f32 + pre * 2.0 + pre * 5.0,
        ],
        "head",
    );
}

#[test]
fn cpu_matches_the_independent_oracle_bit_for_bit_on_every_fixture() {
    for f in all_fixtures() {
        let (y, c) = evaluate_pre(&mut cpu(), &f);
        let (oy, oc) = oracle_pre(&f);
        same_bits(&y, &oy, &format!("{} pre y", f.name));
        same_bits(&c, &oc, &format!("{} pre coefficients", f.name));
        let post = evaluate_post(&mut cpu(), &f, &oc);
        same_bits(
            &post,
            &oracle_post(&f.sublayer, &f.x, &oc, f.streams),
            &format!("{} post", f.name),
        );
        let head = evaluate_head(&mut cpu(), &f);
        same_bits(&head, &oracle_head(&f), &format!("{} head", f.name));
    }
}

#[test]
fn the_block_order_fixture_distinguishes_blocked_from_sequential_dot_products() {
    let f = block_order_fixture();
    let row = &f.hc_fn[..f.flat()];
    let blocked = dot_blocked(row, &f.x);
    let sequential = dot_sequential(row, &f.x);
    assert_ne!(blocked.to_bits(), sequential.to_bits());
    // The backend follows the blocked order, so it reproduces the oracle exactly
    // and therefore differs from a sequential reimplementation.
    let (y, c) = evaluate_pre(&mut cpu(), &f);
    let (oy, oc) = oracle_pre(&f);
    same_bits(&y, &oy, "y");
    same_bits(&c, &oc, "coefficients");
    let mean_blocked = dot_blocked(&f.x, &f.x) / f.x.len() as f32;
    let mean_sequential = dot_sequential(&f.x, &f.x) / f.x.len() as f32;
    assert_ne!(mean_blocked.to_bits(), mean_sequential.to_bits());
}

#[test]
fn hc_pre_coefficients_have_distinct_epsilons() {
    // With every mix zero and a huge hc_eps the softmax/Sinkhorn denominators
    // move, while norm_eps does not touch coefficients at all when hc_fn = 0.
    let mut f = zero_weight_fixture();
    f.iterations = 1;
    f.hc_eps = 0.5;
    let (_, c_hc) = evaluate_pre(&mut cpu(), &f);
    f.hc_eps = 1e-6;
    f.norm_eps = 100.0;
    let (_, c_norm) = evaluate_pre(&mut cpu(), &f);
    f.norm_eps = 1e-6;
    let (_, c_base) = evaluate_pre(&mut cpu(), &f);
    assert_ne!(c_hc, c_base, "hc_eps affects the Sinkhorn denominators");
    assert_eq!(
        c_norm, c_base,
        "norm_eps cannot affect coefficients when hc_fn = 0"
    );
    // With non-zero hc_fn norm_eps does change the mixes.
    let mut g = random_fixture("eps", 2, 3, 3);
    let (_, small) = evaluate_pre(&mut cpu(), &g);
    g.norm_eps = 50.0;
    let (_, large) = evaluate_pre(&mut cpu(), &g);
    assert_ne!(small, large);
}

#[test]
fn geometry_rejects_zero_dimensions_iterations_epsilons_and_overflow() {
    let pre = NumericalPrimitive::HyperConnectionCoefficients;
    let head = NumericalPrimitive::HyperConnectionHead;
    let geometry = |streams, hidden, iterations, norm: f32, hc: f32| {
        HyperConnectionGeometry::new(streams, hidden, iterations, norm, hc)
    };
    let expect = |result: Result<HyperConnectionGeometry, BackendError>,
                  primitive,
                  reason: NumericalGeometryFailure| {
        match result {
            Err(BackendError::NumericalGeometry {
                primitive: actual,
                reason: actual_reason,
            }) => {
                assert_eq!(actual, primitive);
                assert_eq!(actual_reason, reason);
            }
            other => panic!("expected {reason:?}, received {other:?}"),
        }
    };
    let good = ok(geometry(4, 8, 20, 1e-6, 1e-6));
    assert_eq!(good.streams(), 4);
    assert_eq!(good.hidden(), 8);
    assert_eq!(good.sinkhorn_iterations(), 20);
    assert_eq!(good.stream_features(), 32);
    assert_eq!(good.mix_features(), 24);
    assert_eq!(good.coefficient_features(), 24);
    assert_eq!(good.stream_bytes(), 128);
    assert_eq!(good.weight_bytes(), 24 * 32 * 4);
    assert_eq!(good.base_bytes(), 96);
    assert_eq!(good.scale_bytes(), 12);
    assert_eq!(good.hidden_bytes(), 32);
    assert_eq!(good.coefficient_bytes(), 96);
    expect(
        geometry(0, 8, 20, 1e-6, 1e-6),
        pre,
        NumericalGeometryFailure::ZeroDimension,
    );
    expect(
        geometry(4, 0, 20, 1e-6, 1e-6),
        pre,
        NumericalGeometryFailure::ZeroDimension,
    );
    expect(
        geometry(4, 8, 0, 1e-6, 1e-6),
        pre,
        NumericalGeometryFailure::Iterations,
    );
    for bad in [0.0_f32, -1e-6, f32::NAN, f32::INFINITY] {
        expect(
            geometry(4, 8, 20, bad, 1e-6),
            pre,
            NumericalGeometryFailure::Epsilon,
        );
        expect(
            geometry(4, 8, 20, 1e-6, bad),
            pre,
            NumericalGeometryFailure::Epsilon,
        );
    }
    for (streams, hidden) in [
        (u64::MAX, 8),
        (4, u64::MAX),
        (1 << 31, 1 << 31),
        (1 << 20, 1 << 40),
        (4, 1 << 60),
    ] {
        expect(
            geometry(streams, hidden, 20, 1e-6, 1e-6),
            pre,
            NumericalGeometryFailure::Overflow,
        );
    }
    let collapse = |streams, hidden, norm: f32, hc: f32| {
        StreamCollapseGeometry::new(streams, hidden, norm, hc)
    };
    let good = ok(collapse(4, 8, 1e-6, 1e-6));
    assert_eq!(good.stream_features(), 32);
    assert_eq!(good.stream_bytes(), 128);
    assert_eq!(good.weight_bytes(), 4 * 32 * 4);
    assert_eq!(good.base_bytes(), 16);
    assert_eq!(good.scale_bytes(), 4);
    assert_eq!(good.output_bytes(), 32);
    for (streams, hidden) in [(0, 8), (4, 0)] {
        assert!(matches!(
            collapse(streams, hidden, 1e-6, 1e-6),
            Err(BackendError::NumericalGeometry {
                primitive,
                reason: NumericalGeometryFailure::ZeroDimension
            }) if primitive == head
        ));
    }
    for bad in [0.0_f32, -1.0, f32::NAN, f32::INFINITY] {
        assert!(matches!(
            collapse(4, 8, bad, 1e-6),
            Err(BackendError::NumericalGeometry {
                reason: NumericalGeometryFailure::Epsilon,
                ..
            })
        ));
        assert!(matches!(
            collapse(4, 8, 1e-6, bad),
            Err(BackendError::NumericalGeometry {
                reason: NumericalGeometryFailure::Epsilon,
                ..
            })
        ));
    }
    for (streams, hidden) in [
        (u64::MAX, 8),
        (4, u64::MAX),
        (1 << 32, 1 << 32),
        (1 << 31, 1 << 40),
    ] {
        assert!(matches!(
            collapse(streams, hidden, 1e-6, 1e-6),
            Err(BackendError::NumericalGeometry {
                reason: NumericalGeometryFailure::Overflow,
                ..
            })
        ));
    }
}

fn alloc(b: &mut ReferenceDeviceMemory, bytes: u64) -> ReferenceAllocation {
    ok(b.allocate_device_bytes(bytes))
}

struct Operands {
    streams: ReferenceAllocation,
    hc_fn: ReferenceAllocation,
    base: ReferenceAllocation,
    scale: ReferenceAllocation,
    mixed: ReferenceAllocation,
    coefficients: ReferenceAllocation,
}

fn operands(b: &mut ReferenceDeviceMemory, g: HyperConnectionGeometry) -> Operands {
    Operands {
        streams: alloc(b, g.stream_bytes() + 8),
        hc_fn: alloc(b, g.weight_bytes() + 8),
        base: alloc(b, g.base_bytes() + 8),
        scale: alloc(b, g.scale_bytes() + 8),
        mixed: alloc(b, g.hidden_bytes() + 8),
        coefficients: alloc(b, g.coefficient_bytes() + 8),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Coefficients,
    Mix,
}

impl Op {
    fn slots(self) -> &'static [usize] {
        match self {
            Self::Coefficients => &[0, 1, 2, 3, 5],
            Self::Mix => &[0, 5, 4],
        }
    }
}

fn run_op(
    op: Op,
    b: &mut ReferenceDeviceMemory,
    g: HyperConnectionGeometry,
    o: &mut Operands,
    lengths: [u64; 6],
    offsets: [u64; 6],
) -> Result<(), BackendError> {
    let streams = ok(DeviceAllocationView::new(
        &o.streams, offsets[0], lengths[0],
    ));
    match op {
        Op::Coefficients => {
            let hc_fn = ok(DeviceAllocationView::new(&o.hc_fn, offsets[1], lengths[1]));
            let base = ok(DeviceAllocationView::new(&o.base, offsets[2], lengths[2]));
            let scale = ok(DeviceAllocationView::new(&o.scale, offsets[3], lengths[3]));
            let coefficients = ok(DeviceAllocationViewMut::new(
                &mut o.coefficients,
                offsets[5],
                lengths[5],
            ));
            b.execute_hyper_connection_coefficients(streams, hc_fn, base, scale, g, coefficients)
        }
        Op::Mix => {
            let coefficients = ok(DeviceAllocationView::new(
                &o.coefficients,
                offsets[5],
                lengths[5],
            ));
            let mixed = ok(DeviceAllocationViewMut::new(
                &mut o.mixed,
                offsets[4],
                lengths[4],
            ));
            b.execute_hyper_connection_mix(streams, coefficients, g, mixed)
        }
    }
}

fn exact_lengths(g: HyperConnectionGeometry) -> [u64; 6] {
    [
        g.stream_bytes(),
        g.weight_bytes(),
        g.base_bytes(),
        g.scale_bytes(),
        g.hidden_bytes(),
        g.coefficient_bytes(),
    ]
}

#[test]
fn coefficients_and_mix_reject_every_wrong_span_and_misaligned_offset_before_backend_work() {
    let g = ok(HyperConnectionGeometry::new(2, 3, 4, 1e-6, 1e-6));
    let operand_names = [
        NumericalOperand::Streams,
        NumericalOperand::Weights,
        NumericalOperand::Base,
        NumericalOperand::Scale,
        NumericalOperand::Output,
        NumericalOperand::Coefficients,
    ];
    for op in [Op::Coefficients, Op::Mix] {
        let mut b = cpu();
        let mut o = operands(&mut b, g);
        let exact = exact_lengths(g);
        let before = ok(b.probe().timeline()).len();
        for &slot in op.slots() {
            for delta in [-4_i64, 4] {
                let mut lengths = exact;
                lengths[slot] = (lengths[slot] as i64 + delta) as u64;
                match run_op(op, &mut b, g, &mut o, lengths, [0; 6]) {
                    Err(BackendError::NumericalSpan {
                        operand,
                        expected,
                        actual,
                    }) => {
                        assert_eq!(operand, operand_names[slot], "{op:?} slot {slot}");
                        assert_eq!(expected, exact[slot]);
                        assert_eq!(actual, lengths[slot]);
                    }
                    other => panic!("{op:?} slot {slot} delta {delta}: {other:?}"),
                }
            }
            let mut offsets = [0; 6];
            offsets[slot] = 2;
            match run_op(op, &mut b, g, &mut o, exact, offsets) {
                Err(BackendError::NumericalAlignment {
                    operand,
                    offset: 2,
                    alignment: 4,
                }) => assert_eq!(operand, operand_names[slot], "{op:?} slot {slot}"),
                other => panic!("{op:?} slot {slot} offset: {other:?}"),
            }
        }
        assert_eq!(ok(b.probe().timeline()).len(), before, "no backend work");
        assert!(
            run_op(op, &mut b, g, &mut o, exact, [4; 6]).is_ok(),
            "{op:?}"
        );
    }
}

#[test]
fn coefficients_and_mix_reject_a_foreign_device_operand_for_each_slot() {
    let g = ok(HyperConnectionGeometry::new(2, 3, 4, 1e-6, 1e-6));
    for op in [Op::Coefficients, Op::Mix] {
        for &foreign in op.slots() {
            let mut b = cpu();
            let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 1 << 20);
            let mut o = operands(&mut b, g);
            let replacement = operands(&mut other, g);
            match foreign {
                0 => o.streams = replacement.streams,
                1 => o.hc_fn = replacement.hc_fn,
                2 => o.base = replacement.base,
                3 => o.scale = replacement.scale,
                4 => o.mixed = replacement.mixed,
                _ => o.coefficients = replacement.coefficients,
            }
            let before = ok(b.probe().timeline()).len();
            assert!(
                matches!(
                    run_op(op, &mut b, g, &mut o, exact_lengths(g), [0; 6]),
                    Err(BackendError::AllocationDeviceMismatch { .. })
                ),
                "{op:?} slot {foreign}"
            );
            assert_eq!(ok(b.probe().timeline()).len(), before);
        }
    }
}

#[test]
fn hc_post_and_head_reject_wrong_spans_alignment_and_foreign_devices() {
    let g = ok(HyperConnectionGeometry::new(2, 3, 4, 1e-6, 1e-6));
    let post_exact = [
        g.hidden_bytes(),
        g.stream_bytes(),
        g.coefficient_bytes(),
        g.stream_bytes(),
    ];
    let post_operands = [
        NumericalOperand::Sublayer,
        NumericalOperand::Streams,
        NumericalOperand::Coefficients,
        NumericalOperand::Output,
    ];
    for foreign in [None, Some(0), Some(1), Some(2), Some(3)] {
        for slot in 0..4 {
            for (delta, offset) in [(-4_i64, 0_u64), (4, 0), (0, 2)] {
                let mut b = cpu();
                let mut other = ReferenceDeviceMemory::with_reported_capacity_on_ordinal(1, 4096);
                let mut allocations: Vec<ReferenceAllocation> = post_exact
                    .iter()
                    .enumerate()
                    .map(|(index, bytes)| {
                        if foreign == Some(index) {
                            alloc(&mut other, bytes + 16)
                        } else {
                            alloc(&mut b, bytes + 16)
                        }
                    })
                    .collect();
                let mut lengths = post_exact;
                lengths[slot] = (lengths[slot] as i64 + delta) as u64;
                let mut offsets = [0_u64; 4];
                offsets[slot] = offset;
                let output = allocations.pop().expect("output allocation");
                let mut output = output;
                let result = b.execute_hyper_connection_post(
                    ok(DeviceAllocationView::new(
                        &allocations[0],
                        offsets[0],
                        lengths[0],
                    )),
                    ok(DeviceAllocationView::new(
                        &allocations[1],
                        offsets[1],
                        lengths[1],
                    )),
                    ok(DeviceAllocationView::new(
                        &allocations[2],
                        offsets[2],
                        lengths[2],
                    )),
                    g,
                    ok(DeviceAllocationViewMut::new(
                        &mut output,
                        offsets[3],
                        lengths[3],
                    )),
                );
                match (foreign, delta, offset) {
                    (Some(index), _, _) => {
                        // The first failing check in operand order wins, so only
                        // assert the mismatch when no earlier operand is wrong.
                        if slot >= index {
                            assert!(
                                matches!(
                                    result,
                                    Err(BackendError::AllocationDeviceMismatch { .. })
                                ),
                                "foreign {index} slot {slot}: {result:?}"
                            );
                        }
                    }
                    (None, 0, 2) => assert!(
                        matches!(result, Err(BackendError::NumericalAlignment {
                            operand, offset: 2, alignment: 4
                        }) if operand == post_operands[slot]),
                        "slot {slot}: {result:?}"
                    ),
                    (None, _, _) => assert!(
                        matches!(result, Err(BackendError::NumericalSpan {
                            operand, ..
                        }) if operand == post_operands[slot]),
                        "slot {slot} delta {delta}: {result:?}"
                    ),
                }
            }
        }
    }
    let collapse = ok(StreamCollapseGeometry::new(2, 3, 1e-6, 1e-6));
    let head_exact = [
        collapse.stream_bytes(),
        collapse.weight_bytes(),
        collapse.base_bytes(),
        collapse.scale_bytes(),
        collapse.output_bytes(),
    ];
    let head_operands = [
        NumericalOperand::Streams,
        NumericalOperand::Weights,
        NumericalOperand::Base,
        NumericalOperand::Scale,
        NumericalOperand::Output,
    ];
    for slot in 0..5 {
        for (delta, offset) in [(-4_i64, 0_u64), (4, 0), (0, 2)] {
            let mut b = cpu();
            let mut allocations: Vec<ReferenceAllocation> = head_exact
                .iter()
                .map(|bytes| alloc(&mut b, bytes + 16))
                .collect();
            let mut lengths = head_exact;
            lengths[slot] = (lengths[slot] as i64 + delta) as u64;
            let mut offsets = [0_u64; 5];
            offsets[slot] = offset;
            let mut output = allocations.pop().expect("output allocation");
            let result = b.execute_hyper_connection_head(
                ok(DeviceAllocationView::new(
                    &allocations[0],
                    offsets[0],
                    lengths[0],
                )),
                ok(DeviceAllocationView::new(
                    &allocations[1],
                    offsets[1],
                    lengths[1],
                )),
                ok(DeviceAllocationView::new(
                    &allocations[2],
                    offsets[2],
                    lengths[2],
                )),
                ok(DeviceAllocationView::new(
                    &allocations[3],
                    offsets[3],
                    lengths[3],
                )),
                collapse,
                ok(DeviceAllocationViewMut::new(
                    &mut output,
                    offsets[4],
                    lengths[4],
                )),
            );
            if delta == 0 && offset == 2 {
                assert!(
                    matches!(result, Err(BackendError::NumericalAlignment {
                        operand, offset: 2, alignment: 4
                    }) if operand == head_operands[slot]),
                    "head slot {slot}: {result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(BackendError::NumericalSpan {
                        operand, ..
                    }) if operand == head_operands[slot]),
                    "head slot {slot} delta {delta}: {result:?}"
                );
            }
        }
    }
}

#[test]
fn outputs_touch_only_their_own_spans_and_leave_inputs_unchanged() {
    let f = random_fixture("isolation", 3, 5, 5);
    let g = f.geometry();
    let mut b = cpu();
    let bytes_of = |values: &[f32]| f32_bytes(values);
    let put = |b: &mut ReferenceDeviceMemory, values: &[f32], padding: u64| {
        let data = bytes_of(values);
        let mut allocation = ok(b.allocate_device_bytes(data.len() as u64 + padding));
        ok(b.populate_device_allocation_from_host(&mut allocation, 4, &data[..]));
        allocation
    };
    let x = put(&mut b, &f.x, 8);
    let w = put(&mut b, &f.hc_fn, 8);
    let base = put(&mut b, &f.base, 8);
    let scale = put(&mut b, &f.scale, 8);
    let mut mixed = ok(b.allocate_device_bytes(g.hidden_bytes() + 8));
    ok(b.populate_device_allocation_from_host(
        &mut mixed,
        0,
        &vec![0xaa; g.hidden_bytes() as usize + 8],
    ));
    let mut coefficients = ok(b.allocate_device_bytes(g.coefficient_bytes() + 8));
    ok(b.populate_device_allocation_from_host(
        &mut coefficients,
        0,
        &vec![0xbb; g.coefficient_bytes() as usize + 8],
    ));
    ok(b.wait());
    let input_before = ok(b.read_allocation_bytes(&x, 0, g.stream_bytes() + 8));
    ok(b.execute_hyper_connection_coefficients(
        ok(DeviceAllocationView::new(&x, 4, g.stream_bytes())),
        ok(DeviceAllocationView::new(&w, 4, g.weight_bytes())),
        ok(DeviceAllocationView::new(&base, 4, g.base_bytes())),
        ok(DeviceAllocationView::new(&scale, 4, g.scale_bytes())),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut coefficients,
            4,
            g.coefficient_bytes(),
        )),
    ));
    ok(b.wait());
    ok(b.execute_hyper_connection_mix(
        ok(DeviceAllocationView::new(&x, 4, g.stream_bytes())),
        ok(DeviceAllocationView::new(
            &coefficients,
            4,
            g.coefficient_bytes(),
        )),
        g,
        ok(DeviceAllocationViewMut::new(
            &mut mixed,
            4,
            g.hidden_bytes(),
        )),
    ));
    ok(b.wait());
    assert_eq!(
        ok(b.read_allocation_bytes(&x, 0, g.stream_bytes() + 8)),
        input_before
    );
    let mixed_bytes = ok(b.read_allocation_bytes(&mixed, 0, g.hidden_bytes() + 8));
    assert_eq!(&mixed_bytes[..4], &[0xaa; 4]);
    assert_eq!(&mixed_bytes[mixed_bytes.len() - 4..], &[0xaa; 4]);
    let coefficient_bytes =
        ok(b.read_allocation_bytes(&coefficients, 0, g.coefficient_bytes() + 8));
    assert_eq!(&coefficient_bytes[..4], &[0xbb; 4]);
    assert_eq!(
        &coefficient_bytes[coefficient_bytes.len() - 4..],
        &[0xbb; 4]
    );
    let (oracle_y, oracle_c) = oracle_pre(&f);
    let decode = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    };
    same_bits(
        &decode(&mixed_bytes[4..mixed_bytes.len() - 4]),
        &oracle_y,
        "y",
    );
    same_bits(
        &decode(&coefficient_bytes[4..coefficient_bytes.len() - 4]),
        &oracle_c,
        "coefficients",
    );
}

#[test]
fn injected_execute_and_synchronize_faults_surface_as_typed_reference_faults() {
    let f = random_fixture("faults", 2, 3, 2);
    for (primitive, stage) in [
        NumericalPrimitive::HyperConnectionCoefficients,
        NumericalPrimitive::HyperConnectionMix,
        NumericalPrimitive::HyperConnectionPost,
        NumericalPrimitive::HyperConnectionHead,
    ]
    .into_iter()
    .flat_map(|p| {
        [
            NumericalExecutionOperation::Execute,
            NumericalExecutionOperation::Synchronize,
        ]
        .map(|s| (p, s))
    }) {
        let faults = match stage {
            NumericalExecutionOperation::Execute => {
                ReferenceFaultPlan::new().fail_numerical_on_call(primitive, 1)
            }
            NumericalExecutionOperation::Synchronize => {
                ReferenceFaultPlan::new().fail_wait_on_call(1)
            }
        };
        let mut b = ReferenceDeviceMemory::with_reported_capacity_and_fault_plan(1 << 20, faults);
        let g = f.geometry();
        let c = collapse_geometry_for(&f);
        let mut streams = ok(b.allocate_device_bytes(g.stream_bytes()));
        let mut weights = ok(b.allocate_device_bytes(g.weight_bytes()));
        let mut small = ok(b.allocate_device_bytes(g.base_bytes()));
        let mut scale = ok(b.allocate_device_bytes(g.scale_bytes()));
        let mut hidden = ok(b.allocate_device_bytes(g.hidden_bytes()));
        let mut coefficients = ok(b.allocate_device_bytes(g.coefficient_bytes()));
        let mut new_streams = ok(b.allocate_device_bytes(g.stream_bytes()));
        let mut head_weights = ok(b.allocate_device_bytes(c.weight_bytes()));
        let mut head_base = ok(b.allocate_device_bytes(c.base_bytes()));
        let mut head_scale = ok(b.allocate_device_bytes(c.scale_bytes()));
        let result = match (primitive, stage) {
            (
                NumericalPrimitive::HyperConnectionCoefficients,
                NumericalExecutionOperation::Execute,
            ) => b.execute_hyper_connection_coefficients(
                ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
                ok(DeviceAllocationView::new(&weights, 0, g.weight_bytes())),
                ok(DeviceAllocationView::new(&small, 0, g.base_bytes())),
                ok(DeviceAllocationView::new(&scale, 0, g.scale_bytes())),
                g,
                ok(DeviceAllocationViewMut::new(
                    &mut coefficients,
                    0,
                    g.coefficient_bytes(),
                )),
            ),
            (NumericalPrimitive::HyperConnectionCoefficients, _) => b.wait(),
            (NumericalPrimitive::HyperConnectionMix, NumericalExecutionOperation::Execute) => b
                .execute_hyper_connection_mix(
                    ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
                    ok(DeviceAllocationView::new(
                        &coefficients,
                        0,
                        g.coefficient_bytes(),
                    )),
                    g,
                    ok(DeviceAllocationViewMut::new(
                        &mut hidden,
                        0,
                        g.hidden_bytes(),
                    )),
                ),
            (NumericalPrimitive::HyperConnectionMix, _) => b.wait(),
            (NumericalPrimitive::HyperConnectionPost, NumericalExecutionOperation::Execute) => b
                .execute_hyper_connection_post(
                    ok(DeviceAllocationView::new(&hidden, 0, g.hidden_bytes())),
                    ok(DeviceAllocationView::new(&streams, 0, g.stream_bytes())),
                    ok(DeviceAllocationView::new(
                        &coefficients,
                        0,
                        g.coefficient_bytes(),
                    )),
                    g,
                    ok(DeviceAllocationViewMut::new(
                        &mut new_streams,
                        0,
                        g.stream_bytes(),
                    )),
                ),
            (NumericalPrimitive::HyperConnectionPost, _) => b.wait(),
            (_, NumericalExecutionOperation::Execute) => b.execute_hyper_connection_head(
                ok(DeviceAllocationView::new(&streams, 0, c.stream_bytes())),
                ok(DeviceAllocationView::new(
                    &head_weights,
                    0,
                    c.weight_bytes(),
                )),
                ok(DeviceAllocationView::new(&head_base, 0, c.base_bytes())),
                ok(DeviceAllocationView::new(&head_scale, 0, c.scale_bytes())),
                c,
                ok(DeviceAllocationViewMut::new(
                    &mut hidden,
                    0,
                    c.output_bytes(),
                )),
            ),
            (_, _) => b.wait(),
        };
        match stage {
            NumericalExecutionOperation::Execute => assert!(
                matches!(
                    result,
                    Err(BackendError::ReferenceNumericalFault {
                        primitive: actual,
                        operation: NumericalExecutionOperation::Execute,
                        call: 1
                    }) if actual == primitive
                ),
                "{primitive:?} {stage:?}: {result:?}"
            ),
            NumericalExecutionOperation::Synchronize => assert!(
                matches!(
                    result,
                    Err(BackendError::ReferenceMemoryFault {
                        operation: DeviceMemoryOperation::Synchronize,
                        call: 1
                    })
                ),
                "{primitive:?} {stage:?}: {result:?}"
            ),
        }
        for allocation in [
            &mut streams,
            &mut weights,
            &mut small,
            &mut scale,
            &mut hidden,
            &mut coefficients,
            &mut new_streams,
            &mut head_weights,
            &mut head_base,
            &mut head_scale,
        ] {
            ok(b.release_device_allocation(allocation));
        }
    }
}

fn collapse_geometry_for(f: &Fixture) -> StreamCollapseGeometry {
    f.collapse_geometry()
}

#[test]
fn successful_execute_is_journaled_as_completed_numerical_work() {
    let f = random_fixture("journal", 2, 3, 2);
    let mut b = cpu();
    let probe = b.probe();
    let _ = evaluate_pre(&mut b, &f);
    let events = ok(probe.timeline());
    for primitive in [
        NumericalPrimitive::HyperConnectionCoefficients,
        NumericalPrimitive::HyperConnectionMix,
    ] {
        assert!(
            events.iter().any(|event| matches!(
                event.operation(),
                ReferenceOperation::Numerical { primitive: p, operation: NumericalExecutionOperation::Execute }
                    if p == primitive
            ) && event.outcome() == DeviceMemoryOutcome::Completed),
            "{primitive:?}: {events:?}"
        );
    }
    assert!(
        events.iter().any(|event| matches!(
            event.operation(),
            ReferenceOperation::Memory(DeviceMemoryOperation::Synchronize)
        ) && event.outcome() == DeviceMemoryOutcome::Completed),
        "{events:?}"
    );
}
