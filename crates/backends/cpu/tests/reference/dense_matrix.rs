use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_testkit::dense_matrix_cases as cases;

#[test]
fn matrix_products_follow_the_formula() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(1 << 28);
    cases::matrix_products_follow_the_formula(&mut backend, |m, a, length| {
        m.read_allocation_bytes(a, 0, length)
    });
}

#[test]
fn q8_rows_decode_by_the_formula() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(1 << 28);
    cases::rows_decode_by_the_formula(&mut backend, |m, a, length| {
        m.read_allocation_bytes(a, 0, length)
    });
}

#[test]
fn partial_blocks_are_refused() {
    let mut backend = ReferenceDeviceMemory::with_reported_capacity(1 << 20);
    cases::partial_blocks_are_refused(&mut backend);
}
