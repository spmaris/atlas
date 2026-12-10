use std::{path::PathBuf, process::Command};

use atlas_testkit::ok as require_ok;

fn root() -> PathBuf {
    match std::env::var_os("ATLAS_QWEN4_ROOT") {
        Some(path) => PathBuf::from(path),
        None => {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen4-35B-A3B-OBLITERATED")
        }
    }
}

fn run(args: &[&str]) -> (bool, String, String) {
    let output = require_ok(
        Command::new(env!("CARGO_BIN_EXE_atlas-cli"))
            .args(args)
            .output(),
    );
    (
        output.status.success(),
        require_ok(String::from_utf8(output.stdout)),
        require_ok(String::from_utf8(output.stderr)),
    )
}

/// Needs the real checkpoint: `ATLAS_QWEN4_ROOT` names its directory.
#[test]
#[ignore = "needs the real Qwen4-35B-A3B checkpoint"]
fn real_checkpoint_plans_284_operations_and_10444_groups() {
    let root = root();
    let index = root.join("model.safetensors.index.json");
    let config = root.join("config.json");
    let (success, stdout, stderr) = run(&[
        "plan",
        "--checkpoint",
        &index.to_string_lossy(),
        "--model",
        "qwen4",
        "--config",
        &config.to_string_lossy(),
    ]);
    assert!(success, "{stderr}");
    assert!(stdout.contains("plan=qwen4 "), "{stdout}");
    assert!(stdout.contains(" groups=10444 "), "{stdout}");
    assert!(stdout.contains(" operations=284 "), "{stdout}");
}

/// The chat of a Qwen4 checkpoint runs through the normal generation path.
#[test]
#[ignore = "needs the real Qwen4-35B-A3B checkpoint"]
fn real_checkpoint_chat_generates_text() {
    let root = root();
    let (success, stdout, stderr) = run(&[
        "chat",
        "--checkpoint",
        &root.to_string_lossy(),
        "--backend",
        "cpu",
        "--prompt",
        "What is the capital of France?",
        "--max-new-tokens",
        "8",
    ]);
    assert!(success, "{stderr}");
    assert!(!stdout.trim().is_empty(), "{stdout}");
}
