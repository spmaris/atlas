use std::io::Write;

fn main() {
    if std::env::var_os("CARGO_FEATURE_ROCM").is_none() {
        return;
    }
    let rocm_path = match std::env::var_os("ROCM_PATH") {
        Some(value) => std::path::PathBuf::from(value),
        None => std::path::PathBuf::from("/opt/rocm"),
    };
    for directive in [
        "cargo:rerun-if-changed=native/atlas_hip_bridge.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_bridge.cpp".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_bf16.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_math.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_exp_fast.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_exp_fast_table.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_block_dot.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_fp4.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_launch.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_flow.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_profile.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hip_helpers.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_embedding.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_linear.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_wide_linear.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_attention_prefix.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_prefix_attention.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_expert.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_expert_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_block_scaled_fp8.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_hyper_connection.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_engram_gate.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_latent_attention.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_quantization.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_compressor_pool.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_device_copy.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_overlapped_compressor_pool.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_indexer.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_row_gather.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_argmax_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_top1_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_common.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_tiled.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_stored.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_parallel.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear_group.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear_routed.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear_rows16.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_linear_rows_chunk.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_fast_linear.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_fast_glu.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_fast_int8.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_fast_mix.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_e2m1.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_e2m1.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_rows.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_rows.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_route.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_route.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_routed.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_wide.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_large.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_experts_fast.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_glu_rows.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_wave_rows.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_lane_rows.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_hyper.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_hyper_chunk.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_hyper_parallel.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_hyper_chain.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_hyper_plain.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_gdn.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_gdn_chunk.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_gdn_recurrence.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_attention.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_head.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_attention_heads.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_attention_split.inc".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_attention_rows.h".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_attention_fast.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_indexer.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_ngram.hip".to_owned(),
        "cargo:rerun-if-changed=native/atlas_qwen4_ngram_chunk.inc".to_owned(),
        format!(
            "cargo:rustc-link-search=native={}",
            rocm_path.join("lib").display()
        ),
        "cargo:rustc-link-lib=dylib=amdhip64".to_owned(),
        "cargo:rustc-link-lib=dylib=hsa-runtime64".to_owned(),
    ] {
        match emit_directive(&directive) {
            Ok(()) => {}
            Err(source) => report_failure_and_exit("failed to emit Cargo build directive", &source),
        }
    }
    let hipcc = rocm_path.join("bin/hipcc");
    let compile_result = cc::Build::new()
        .compiler(hipcc)
        .cpp(true)
        .std("c++17")
        .define("__HIP_PLATFORM_AMD__", None)
        // HIP defaults to -ffp-contract=fast, which lets inlined header helpers
        // such as __fmul_rn/__fadd_rn fuse into FMA at -O3 despite per-file
        // pragmas. Atlas kernels must round every multiply and add separately
        // to match the CPU reference.
        .flag("-ffp-contract=off")
        .include(rocm_path.join("include"))
        .file("native/atlas_hip_bridge.cpp")
        .file("native/atlas_embedding.hip")
        .file("native/atlas_linear.hip")
        .file("native/atlas_wide_linear.hip")
        .file("native/atlas_attention_prefix.hip")
        .file("native/atlas_prefix_attention.hip")
        .file("native/atlas_expert.hip")
        .file("native/atlas_expert_rows.hip")
        .file("native/atlas_block_scaled_fp8.hip")
        .file("native/atlas_hyper_connection.hip")
        .file("native/atlas_engram_gate.hip")
        .file("native/atlas_latent_attention.hip")
        .file("native/atlas_quantization.hip")
        .file("native/atlas_compressor_pool.hip")
        .file("native/atlas_device_copy.hip")
        .file("native/atlas_overlapped_compressor_pool.hip")
        .file("native/atlas_indexer.hip")
        .file("native/atlas_row_gather.hip")
        .file("native/atlas_argmax_rows.hip")
        .file("native/atlas_top1_rows.hip")
        .file("native/atlas_qwen4_linear.hip")
        .file("native/atlas_qwen4_linear_routed.hip")
        .file("native/atlas_qwen4_linear_rows.hip")
        .file("native/atlas_qwen4_linear_rows16.hip")
        .file("native/atlas_qwen4_fast_glu.hip")
        .file("native/atlas_qwen4_fast_linear.hip")
        .file("native/atlas_qwen4_rows.hip")
        .file("native/atlas_qwen4_e2m1.hip")
        .file("native/atlas_qwen4_experts.hip")
        .file("native/atlas_qwen4_experts_rows.hip")
        .file("native/atlas_qwen4_route.hip")
        .file("native/atlas_qwen4_experts_routed.hip")
        .file("native/atlas_qwen4_hyper.hip")
        .file("native/atlas_qwen4_gdn.hip")
        .file("native/atlas_qwen4_attention.hip")
        .file("native/atlas_qwen4_attention_fast.hip")
        .file("native/atlas_qwen4_indexer.hip")
        .file("native/atlas_qwen4_ngram.hip")
        .try_compile("atlas_hip_bridge");
    match compile_result {
        Ok(()) => {}
        Err(source) => report_failure_and_exit("failed to compile Atlas HIP bridge", &source),
    }
}

fn emit_directive(directive: &str) -> Result<(), std::io::Error> {
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    match output.write_all(directive.as_bytes()) {
        Ok(()) => match output.write_all(b"\n") {
            Ok(()) => Ok(()),
            Err(source) => Err(source),
        },
        Err(source) => Err(source),
    }
}

fn report_failure_and_exit(context: &str, error: &dyn std::fmt::Display) -> ! {
    let stderr = std::io::stderr();
    let mut output = stderr.lock();
    match writeln!(output, "atlas-backend-rocm build error: {context}: {error}") {
        Ok(()) | Err(_) => std::process::exit(1),
    }
}
