use atlas_backend_cpu::ReferenceDeviceMemory;
use atlas_testkit::backend::blocks_of_32 as cases;

#[test]
fn products_over_blocks_of_32_equal_the_reference() {
    cases::products_equal_the_reference(&mut ReferenceDeviceMemory::new());
}

#[test]
fn fp8_and_fp4_fake_quantisation_equal_the_reference() {
    cases::fake_quantisation_equals_the_reference(&mut ReferenceDeviceMemory::new());
}
