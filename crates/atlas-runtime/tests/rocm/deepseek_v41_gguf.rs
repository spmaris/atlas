use super::deepseek_v41::{ROCM, cases};

#[path = "../runtime/deepseek_v41_gguf_cases.rs"]
mod gguf;

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_gguf_lossless_files_equal_the_reference() {
    gguf::lossless_files_equal_the_reference(&ROCM);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_gguf_quantised_files_equal_their_decoded_values() {
    gguf::quantised_files_equal_their_decoded_values(&ROCM);
}

#[test]
#[ignore = "requires ROCm ordinal 0 and /dev/kfd"]
fn rocm_deepseek_v41_gguf_quantised_prompts_and_reuse() {
    gguf::quantised_prompts_and_reuse(&ROCM);
}
