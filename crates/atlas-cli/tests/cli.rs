use std::{fs, process::Command};

use atlas_testkit::ok as require_ok;

fn checkpoint(names: &[String]) -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = require_ok(tempfile::tempdir());
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    let mut offset = 0_u64;
    for name in names {
        let shape = synthetic_fixture_shape(name);
        let byte_len = shape.iter().product::<u64>() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[offset,offset+byte_len]}),
        );
        offset += byte_len;
        payload.extend(std::iter::repeat_n(0_u8, byte_len as usize));
    }
    let header = require_ok(serde_json::to_vec(&header));
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    bytes.extend_from_slice(&payload);
    let path = directory.path().join("model.safetensors");
    require_ok(fs::write(&path, bytes));
    (directory, path)
}

fn synthetic_fixture_shape(name: &str) -> Vec<u64> {
    if name == "token_embedding.weight" || name == "lm_head.weight" {
        vec![16, 8]
    } else if name.ends_with("router.weight")
        || (name.contains(".attention.") && !name.ends_with("norm.weight"))
        || name.contains(".experts.")
    {
        vec![8, 8]
    } else if name == "final_norm.weight" || name.ends_with(".attention.norm.weight") {
        vec![8]
    } else {
        vec![1]
    }
}

fn synthetic_names() -> Vec<String> {
    let mut names = vec!["token_embedding.weight".to_owned()];
    for layer in 0..2 {
        for projection in ["norm", "query", "key", "value", "output"] {
            names.push(format!("layers.{layer}.attention.{projection}.weight"));
        }
        names.push(format!("layers.{layer}.router.weight"));
        for expert in 0..8 {
            for projection in ["gate", "up", "down"] {
                names.push(format!(
                    "layers.{layer}.experts.{expert}.{projection}.weight"
                ));
            }
        }
    }
    names.push("final_norm.weight".to_owned());
    names.push("lm_head.weight".to_owned());
    names
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_atlas-cli")
}

#[test]
fn log_level_is_accepted_before_and_after_the_subcommand() {
    for arguments in [
        &["--log-level", "debug", "devices", "--backend", "cpu"][..],
        &["devices", "--backend", "cpu", "--log-level", "debug"][..],
    ] {
        let output = require_ok(Command::new(binary()).args(arguments).output());
        assert!(output.status.success(), "{arguments:?}");
    }
}

#[test]
fn unknown_log_level_is_rejected() {
    let output = require_ok(
        Command::new(binary())
            .args(["--log-level", "verbose", "devices", "--backend", "cpu"])
            .output(),
    );
    let stderr = require_ok(String::from_utf8(output.stderr));
    assert!(!output.status.success());
    assert!(stderr.contains("verbose"), "{stderr}");
}

#[test]
fn inspect_checkpoint_reports_shards_and_tensor_locations() {
    let (_directory, path) = checkpoint(&["weight".to_owned()]);
    let output = require_ok(
        Command::new(binary())
            .args(["inspect-checkpoint", "--checkpoint"])
            .arg(path)
            .output(),
    );
    let stdout = require_ok(String::from_utf8(output.stdout));
    assert!(output.status.success());
    assert!(stdout.contains("shards=1 tensors=1"));
    assert!(stdout.contains("weight shard=0 range="));
}

#[test]
fn plan_builds_synthetic_model_through_runtime() {
    let (_directory, path) = checkpoint(&synthetic_names());
    let output = require_ok(
        Command::new(binary())
            .args(["plan", "--checkpoint"])
            .arg(path)
            .args(["--model", "synthetic"])
            .output(),
    );
    let stdout = require_ok(String::from_utf8(output.stdout));
    assert!(output.status.success());
    assert!(stdout.contains("plan=synthetic-sparse-moe"));
    assert!(stdout.contains("routed_operations=2"));
    assert!(stdout.contains("routed_candidates=16"));
    assert!(stdout.contains("max_active_total=4"));
    assert!(stdout.contains("routed_top_k=2"));
    assert!(stdout.contains("exclusions=none"));
}

#[test]
fn malformed_checkpoint_exits_non_zero() {
    let directory = require_ok(tempfile::tempdir());
    let path = directory.path().join("bad.safetensors");
    require_ok(fs::write(&path, b"bad"));
    let output = require_ok(
        Command::new(binary())
            .args(["inspect-checkpoint", "--checkpoint"])
            .arg(path)
            .output(),
    );
    assert!(!output.status.success());
}

#[test]
fn devices_reports_the_cpu_reference_when_requested() {
    let output = require_ok(
        Command::new(binary())
            .args(["devices", "--backend", "cpu", "--select", "cpu:0"])
            .output(),
    );
    let stdout = require_ok(String::from_utf8(output.stdout));
    assert!(output.status.success());
    assert!(stdout.contains("Atlas CPU reference"));
    assert!(stdout.contains("selected backend=cpu ordinal=0"));
}

#[test]
fn help_and_version_are_successful_control_flow() {
    for argument in ["--help", "--version"] {
        let output = require_ok(Command::new(binary()).arg(argument).output());
        assert!(output.status.success(), "{argument} exited unsuccessfully");
    }
    let version_output = require_ok(Command::new(binary()).arg("--version").output());
    let stdout = require_ok(String::from_utf8(version_output.stdout));
    assert!(stdout.contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn deepseek_plan_requires_an_explicit_config_path() {
    let (_directory, path) = checkpoint(&["embed.weight".to_owned()]);
    let output = require_ok(
        Command::new(binary())
            .args(["plan", "--checkpoint"])
            .arg(path)
            .args(["--model", "deepseek"])
            .output(),
    );
    let stderr = require_ok(String::from_utf8(output.stderr));

    assert!(!output.status.success());
    assert!(stderr.contains("DeepSeek planning requires --config"));
}

#[test]
fn mixed_backend_raw_ordinal_is_rejected_before_device_discovery() {
    let output = require_ok(
        Command::new(binary())
            .args(["devices", "--backend", "all", "--select", "0"])
            .output(),
    );
    let stderr = require_ok(String::from_utf8(output.stderr));

    assert!(!output.status.success());
    assert!(stderr.contains("backend-qualified device identity"));
}

#[test]
fn chat_refuses_zero_new_tokens_and_a_missing_checkpoint_directory() {
    let zero = require_ok(
        Command::new(binary())
            .args([
                "chat",
                "--checkpoint",
                ".",
                "--backend",
                "cpu",
                "--max-new-tokens",
                "0",
            ])
            .output(),
    );
    assert!(!zero.status.success());
    let missing = require_ok(
        Command::new(binary())
            .args([
                "chat",
                "--checkpoint",
                "/nonexistent-atlas-dir",
                "--backend",
                "cpu",
                "--prompt",
                "hi",
            ])
            .output(),
    );
    assert!(!missing.status.success());
}

/// Needs the real checkpoint: `ATLAS_DEEPSEEK_V4_ROOT` names its directory and
/// `ATLAS_ROCM_TEST_ORDINAL` the ROCm device. Least-recently-used eviction frees
/// weight-store space, so one turn must end in an answer.
#[test]
#[ignore = "needs the real DeepSeek-V4-Flash checkpoint and a ROCm device"]
fn real_model_one_turn_answers() {
    let (Ok(root), Ok(ordinal)) = (
        std::env::var("ATLAS_DEEPSEEK_V4_ROOT"),
        std::env::var("ATLAS_ROCM_TEST_ORDINAL"),
    ) else {
        panic!("ATLAS_DEEPSEEK_V4_ROOT and ATLAS_ROCM_TEST_ORDINAL must be set");
    };
    let output = require_ok(
        Command::new(binary())
            .args([
                "chat",
                "--checkpoint",
                &root,
                "--backend",
                "rocm",
                "--select",
                &ordinal,
            ])
            .args(["--max-new-tokens", "4", "--prompt", "What is 2+2?"])
            .output(),
    );
    let stderr = require_ok(String::from_utf8(output.stderr));
    assert!(output.status.success(), "{stderr}");
    assert!(!output.stdout.is_empty());
}

#[test]
#[ignore = "needs the real DeepSeek-V4-Flash checkpoint"]
fn real_checkpoint_directory_holds_a_loadable_tokenizer() {
    let root = require_ok(std::env::var("ATLAS_DEEPSEEK_V4_ROOT"));
    let output = require_ok(
        Command::new(binary())
            .args([
                "chat",
                "--checkpoint",
                &root,
                "--backend",
                "cpu",
                "--prompt",
                "hi",
            ])
            .output(),
    );
    // The tokenizer loads before anything else can fail, so a tokenizer failure would say so.
    let stderr = require_ok(String::from_utf8(output.stderr));
    assert!(!stderr.contains("tokenizer failed"), "{stderr}");
}

#[test]
fn plan_describes_deepseek_v41_without_the_shards_it_excludes() {
    let layout = atlas_testkit::deepseek_v41_fixture::Layout::reduced();
    let checkpoint = layout.write(&layout.excluded_shards());
    let root = checkpoint.root();
    let output = require_ok(
        Command::new(binary())
            .args(["plan", "--model", "deepseek-v41", "--checkpoint"])
            .arg(root.join("model.safetensors.index.json"))
            .arg("--config")
            .arg(root.join("config.json"))
            .output(),
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("plan=deepseek-v4.1-flash tensors=3138 "),
        "{text}"
    );
    assert!(
        text.contains("mtp.:2401:unsupported-execution-scope"),
        "{text}"
    );
}

#[test]
fn chat_answers_with_a_deepseek_v41_checkpoint() {
    let tiny = atlas_testkit::deepseek_v41_chat_fixture::chat_checkpoint();
    let output = require_ok(
        Command::new(binary())
            .args(["--log-level", "info", "chat", "--checkpoint"])
            .arg(tiny.root())
            .args(["--backend", "cpu", "--numerics", "qat", "--context", "256"])
            .args(["--max-new-tokens", "8", "--prompt", "Hello there"])
            .output(),
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(output.stdout.len() > 1, "an empty reply");
    assert!(stderr.contains("memory budget"), "{stderr}");
}
