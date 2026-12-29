//! Rows in pinned host memory: the reference backend keeps them in ordinary
//! memory, gives the same bits with them and refuses them everywhere else.

use crate::support::{allocation, bytes, data};
use atlas_backend::*;
use atlas_backend_cpu::*;
use atlas_core::{ActivationPrecision, StoredDType};
use atlas_testkit::ok;

const HEADS: u64 = 4;
const KV: u64 = 2;
const D: u64 = 8;
const ROW: u64 = KV * D;
const OUTPUT: u64 = HEADS * D * 4;
const CONTEXT: u64 = 24;
/// The first of the attended positions.
const FIRST: u64 = 17;
const TOKENS: u64 = 3;

fn view(a: &ReferenceAllocation) -> DeviceAllocationView<'_, ReferenceAllocation> {
    ok(DeviceAllocationView::new(a, 0, a.byte_len()))
}

fn view_mut(a: &mut ReferenceAllocation) -> DeviceAllocationViewMut<'_, ReferenceAllocation> {
    let length = a.byte_len();
    ok(DeviceAllocationViewMut::new(a, 0, length))
}

fn read(b: &ReferenceDeviceMemory, a: &ReferenceAllocation) -> Vec<u8> {
    ok(b.read_allocation_bytes(a, 0, a.byte_len()))
}

fn rows(
    b: &mut ReferenceDeviceMemory,
    placement: AllocationPlacement,
    bytes: &[u8],
) -> ReferenceAllocation {
    let length = bytes.len() as u64;
    let mut a = match placement {
        AllocationPlacement::Device => ok(b.allocate_device_bytes(length)),
        AllocationPlacement::PinnedHost => ok(b.allocate_host_rows(length)),
    };
    ok(b.populate_device_allocation_from_host(&mut a, 0, bytes));
    a
}

fn refused<T>(result: Result<T, BackendError>) -> bool {
    matches!(result, Err(BackendError::HostRowsNotAccepted { .. }))
}

#[test]
fn host_rows_are_zeroed_populated_copied_back_and_released_once() {
    let mut b = ReferenceDeviceMemory::new();
    let mut a = ok(b.allocate_host_rows(32));
    assert_eq!(a.placement(), AllocationPlacement::PinnedHost);
    assert_eq!(a.byte_len(), 32);
    assert_eq!(read(&b, &a), [0; 32]);
    let device = ok(b.allocate_device_bytes(32));
    assert_eq!(device.placement(), AllocationPlacement::Device);

    ok(b.populate_device_allocation_from_host(&mut a, 8, &[7; 4]));
    ok(b.populate_idle_allocation_from_host(&mut a, 20, &[9; 2]));
    ok(b.order_launches_after_copies());
    let mut expected = [0; 32];
    expected[8..12].fill(7);
    expected[20..22].fill(9);
    let mut copied = [1; 32];
    ok(b.copy_device_bytes_to_host(view(&a), &mut copied));
    assert_eq!(copied, expected);
    assert!(matches!(
        b.populate_device_allocation_from_host(&mut a, 30, &[0; 4]),
        Err(BackendError::DeviceSpanOutOfBounds { .. })
    ));

    ok(b.release_device_allocation(&mut a));
    assert!(a.is_released());
    assert_eq!(a.placement(), AllocationPlacement::PinnedHost);
    assert!(matches!(
        b.release_device_allocation(&mut a),
        Err(BackendError::AllocationAlreadyReleased { .. })
    ));
    assert!(matches!(
        b.allocate_host_rows(0),
        Err(BackendError::ZeroByteDeviceAllocation)
    ));
    assert!(b.allocate_host_rows(1 << 62).is_err());
    ok(b.allocate_host_rows(4));
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    One,
    Selected,
    Rows,
    Sequence,
    SelectedSequence,
}

/// The outputs and both caches after `entry`, with the caches in `placement`.
fn attend(
    entry: Entry,
    placement: AllocationPlacement,
    precision: ActivationPrecision,
) -> Vec<Vec<u8>> {
    let mut b = ReferenceDeviceMemory::new();
    let g = ok(GroupedAttentionGeometry::new(
        HEADS,
        KV,
        D,
        4,
        1e-6,
        1e4,
        CONTEXT,
        precision,
        StoredDType::F32,
    ));
    let earlier = |seed| {
        // Multiples of 1/4 below 8, exact in BF16.
        let values: Vec<f32> = data(seed, (CONTEXT * ROW) as usize)
            .iter()
            .map(|v| (v * 4.0).trunc() / 4.0)
            .collect();
        match precision {
            ActivationPrecision::F32 => bytes(&values),
            ActivationPrecision::Bf16 => values
                .iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        }
    };
    let mut keys = rows(&mut b, placement, &earlier(7));
    let mut values = rows(&mut b, placement, &earlier(8));
    let norm = allocation(&mut b, &bytes(&[0.5; D as usize]));
    let used = match entry {
        Entry::One | Entry::Selected => 1,
        _ => TOKENS,
    };
    let exact = |seed, count: u64| -> Vec<u8> {
        let values: Vec<f32> = data(seed, count as usize)
            .iter()
            .map(|v| (v * 4.0).trunc() / 4.0)
            .collect();
        bytes(&values)
    };
    let inputs: Vec<_> = (0..used as u32)
        .map(|r| {
            [
                allocation(&mut b, &exact(10 + r, HEADS * 2 * D)),
                allocation(&mut b, &exact(20 + r, ROW)),
                allocation(&mut b, &exact(30 + r, ROW)),
            ]
        })
        .collect();
    let groups: Vec<u8> = [0_u32, 2].iter().flat_map(|g| g.to_le_bytes()).collect();
    let groups = allocation(&mut b, &groups);
    let selection = || GroupedAttentionSelection {
        groups: view(&groups),
        count: 2,
        ratio: 4,
        tail_start: 16,
    };
    let mut outs: Vec<_> = (0..used)
        .map(|_| ok(b.allocate_device_bytes(OUTPUT)))
        .collect();
    let inputs_of = |r: usize| GroupedAttentionInputs {
        gated_query: view(&inputs[r][0]),
        key: view(&inputs[r][1]),
        value: view(&inputs[r][2]),
    };
    let norms = GroupedAttentionNorms {
        query: view(&norm),
        key: view(&norm),
    };
    let cache = GroupedAttentionCache {
        keys: view_mut(&mut keys),
        values: view_mut(&mut values),
    };
    match entry {
        Entry::One => ok(b.execute_grouped_attention(
            inputs_of(0),
            norms,
            g,
            FIRST,
            cache,
            view_mut(&mut outs[0]),
        )),
        Entry::Selected => ok(b.execute_grouped_attention_selected(
            inputs_of(0),
            norms,
            g,
            FIRST,
            selection(),
            cache,
            view_mut(&mut outs[0]),
        )),
        Entry::Rows => {
            let mut row = [GroupedAttentionRow {
                inputs: inputs_of(0),
                position: FIRST,
                cache,
                output: view_mut(&mut outs[0]),
            }];
            ok(b.execute_grouped_attention_rows(&norms, g, &mut row));
        }
        Entry::Sequence | Entry::SelectedSequence => {
            let mut sequence: Vec<_> = outs
                .iter_mut()
                .enumerate()
                .map(|(r, out)| GroupedAttentionSequenceRow {
                    inputs: inputs_of(r),
                    output: view_mut(out),
                })
                .collect();
            if matches!(entry, Entry::Sequence) {
                ok(b.execute_grouped_attention_sequence(&norms, g, FIRST, &mut sequence, cache));
            } else {
                let selections: Vec<_> = (0..used).map(|_| selection()).collect();
                ok(b.execute_grouped_attention_selected_sequence(
                    &norms,
                    g,
                    FIRST,
                    &mut sequence,
                    &selections,
                    cache,
                ));
            }
        }
    }
    ok(b.wait());
    let mut all: Vec<_> = outs.iter().map(|out| read(&b, out)).collect();
    all.push(read(&b, &keys));
    all.push(read(&b, &values));
    all
}

#[test]
fn attention_gives_the_same_bits_with_its_caches_in_either_placement() {
    for entry in [
        Entry::One,
        Entry::Selected,
        Entry::Rows,
        Entry::Sequence,
        Entry::SelectedSequence,
    ] {
        for precision in [ActivationPrecision::Bf16, ActivationPrecision::F32] {
            let device = attend(entry, AllocationPlacement::Device, precision);
            let host = attend(entry, AllocationPlacement::PinnedHost, precision);
            assert!(device == host, "{entry:?} {precision:?}");
        }
    }
}

#[test]
fn the_indexer_append_takes_its_key_from_either_placement() {
    let g = ok(Qwen4IndexerGeometry::new(
        2,
        D,
        4,
        4,
        1e-6,
        1e4,
        4,
        ActivationPrecision::F32,
        StoredDType::F32,
    ));
    let append = |entry: u32, placement| {
        let mut b = ReferenceDeviceMemory::new();
        let norm = allocation(&mut b, &bytes(&[0.5; D as usize]));
        let keys: Vec<_> = (0..4)
            .map(|r| rows(&mut b, placement, &bytes(&data(r, D as usize))))
            .collect();
        let mut tail = ok(b.allocate_device_bytes(ok(g.tail_bytes())));
        let mut pooled = ok(b.allocate_device_bytes(ok(g.pooled_bytes())));
        let state = Qwen4IndexerKeys {
            tail: view_mut(&mut tail),
            pooled: view_mut(&mut pooled),
        };
        match entry {
            0 => ok(b.execute_qwen4_indexer_append(view(&keys[0]), view(&norm), g, 3, state)),
            1 => {
                let mut row = [Qwen4IndexerAppendRow {
                    key: view(&keys[0]),
                    position: 3,
                    state,
                }];
                ok(b.execute_qwen4_indexer_append_rows(&view(&norm), g, &mut row));
            }
            _ => {
                let keys: Vec<_> = keys.iter().map(view).collect();
                ok(b.execute_qwen4_indexer_append_sequence(&view(&norm), g, 0, &keys, state));
            }
        }
        [read(&b, &tail), read(&b, &pooled)]
    };
    for entry in 0..3 {
        let device = append(entry, AllocationPlacement::Device);
        assert!(device == append(entry, AllocationPlacement::PinnedHost));
        assert!(device[0].iter().any(|byte| *byte != 0));
    }
}

#[test]
fn other_operations_refuse_host_rows_and_leave_them_alone() {
    let mut b = ReferenceDeviceMemory::new();
    let host = rows(&mut b, AllocationPlacement::PinnedHost, &bytes(&[1.0; 8]));
    let mut target = rows(&mut b, AllocationPlacement::PinnedHost, &[0; 32]);
    let device = allocation(&mut b, &bytes(&[2.0; 8]));
    let mut output = ok(b.allocate_device_bytes(32));

    assert!(refused(
        b.execute_device_copy(view(&host), view_mut(&mut output))
    ));
    assert!(refused(
        b.execute_device_copy(view(&device), view_mut(&mut target))
    ));
    assert!(refused(b.execute_residual_add(
        view(&device),
        view(&host),
        8,
        view_mut(&mut output)
    )));
    let mut floats = [0.0; 8];
    assert!(refused(b.read_f32_slice(view(&host), &mut floats)));
    assert!(refused(b.read_router_scores(view(&host), &mut floats)));
    assert_eq!(read(&b, &target), [0; 32]);
    assert_eq!(read(&b, &output), [0; 32]);
}
