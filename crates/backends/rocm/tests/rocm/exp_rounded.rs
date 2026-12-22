//! The device `atlas_exp_rounded` against (float)exp((double)x) on every float
//! input. No backend operation exposes the exponential itself, so the check is
//! its own HIP program, built from the native header with the flags of build.rs.

use atlas_testkit::ok;
use std::path::PathBuf;
use std::process::Command;

#[test]
#[ignore = "requires an accessible ROCm ordinal, /dev/kfd and hipcc"]
fn exp_rounded_equals_the_double_exp_on_every_float() {
    let rocm =
        std::env::var_os("ROCM_PATH").map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from);
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let scratch = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let program = scratch.join("exp_rounded");
    let built = ok(Command::new(rocm.join("bin/hipcc"))
        .args([
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-D__HIP_PLATFORM_AMD__",
            "-I",
        ])
        .arg(crate_dir.join("native"))
        .arg(crate_dir.join("tests/rocm/exp_rounded.hip"))
        .arg("-o")
        .arg(&program)
        .env("TMPDIR", &scratch)
        .status());
    assert!(built.success(), "hipcc failed: {built}");
    let ordinal = std::env::var("ATLAS_ROCM_TEST_ORDINAL").unwrap_or_else(|_| "0".to_owned());
    let run = ok(Command::new(&program).arg(ordinal).output());
    let report = String::from_utf8_lossy(&run.stdout);
    println!("{report}");
    assert!(run.status.success(), "{}: {report}", run.status);
}
