# Atlas

Atlas is a pure-Rust inference engine for DeepSeek-V4-Flash. It has a ROCm/HIP
backend for AMD GPUs and a scalar CPU reference backend. An independent scalar
oracle that shares no code with the engine is used to check both.

## Status

Atlas generates text with the real DeepSeek-V4-Flash checkpoint through all 43
layers, including the compressed (ratio 128) and indexed (ratio 4) attention
layers, with KV caches and greedy multi-token generation. `atlas-cli chat` is a
terminal chat on top of that:

```bash
cargo run --release -p atlas-cli --features rocm -- chat \
    --checkpoint models/DeepSeek-V4-Flash --backend rocm \
    --prompt 'What is the capital of France?'
# The capital of France is Paris.
```

The checkpoint is about 149 GiB and the routed expert weights do not fit in
device memory, so Atlas keeps them in three tiers (device memory, host memory
and the checkpoint on disk), evicts the least recently used and reloads them as
needed.

Measured with `atlas-cli bench` (six prompts, up to 96 new tokens each, greedy)
on a Radeon RX 7900 XTX (24 GB) with 64 GB of host memory and the checkpoint on
NVMe:

| | |
| --- | --- |
| Steady-state generation | about 6.3 tokens per second (5.5 to 7.8 by prompt) |
| Per-token latency after warm-up | 155 ms median, 200 ms 90th percentile |
| Time to first token | 4 to 10 seconds for prompts of 17 to 55 tokens |

Known limits: the prompt is processed one token at a time, which is why the
first token is slow; the figures above are for DeepSeek-V4-Flash; ROCm is the
only GPU backend; a run holds about 54 GiB of host memory.

Qwen4 (35B, selected by `atlas-cli` from `config.json`) runs on both backends
with logits bit-equal to the oracle. On the same card the BF16 checkpoint
generates about 18 tokens per second, its routed experts streaming from
storage. A 4-bit expert pack (E2M1 codes with per-block scales, 4.5 bits per
weight) keeps every expert in VRAM and generates about 60 tokens per second;
`--parallel-sum` changes the summation order of the dense products for about
73, with different but equally accurate output. `--context <rows>`
(default 4,096) sizes the Qwen4 context; past 2,048 rows the attention indexer
limits each query to the best-scoring key groups, and about 20,000 rows fit
beside the resident pack. On long prompts ROCm logits can differ from the
oracle in the last bit, because the kernels round `exp`, `cos` and `sin`
from double precision.

Generation is greedy by default. `--temperature`, `--top-k` and `--top-p`
switch the chat to seeded sampling (temperature defaults to 1.0); `--seed`
(default 0, so a sampled chat is reproducible) needs one of them.

The chat logs warnings and errors only by default. `--log-level info` restores
the per-token events, which carry the timing fields.

Single-position execution is checked against the oracle on real weights: under
the upstream-QAT numerics policy the CPU reference backend and ROCm are both
bit-identical to it. Real-model generation is checked against the oracle over
short sequences only.

## Requirements

* A Rust toolchain at or above the `rust-version` in `Cargo.toml` (1.88).
  `rust-toolchain.toml` pins the version CI and development use (1.100.1), so
  lints match between a local run and CI.
* For the `rocm` feature only: ROCm with `hipcc`. Without the feature the
  workspace builds and tests on the CPU reference backend alone.
* For the real-model tests only: the DeepSeek-V4-Flash checkpoint at
  `models/DeepSeek-V4-Flash` (about 149 GiB).

## Crates

| Crate | Role |
| --- | --- |
| `atlas-core` | Model plans, identifiers and execution contracts |
| `atlas-checkpoint` | Checkpoint index and payload reading |
| `atlas-models` | Facade re-exporting the model crates under `crates/models/` |
| `atlas-model-api` | Model adapter trait, tensor resolution and the shared error type |
| `atlas-model-deepseek-v4` | DeepSeek V4 Flash adapter |
| `atlas-model-qwen4` | Qwen4 config, tensor inventory, weight groups and plan |
| `atlas-model-synthetic` | Synthetic MoE adapter for tests |
| `atlas-backend` | Backend-neutral traits and types |
| `atlas-backend-cpu` | Scalar reference backend |
| `atlas-backend-rocm` | ROCm/HIP backend, native sources and the `rocm` feature |
| `atlas-tokenizer` | Byte-level BPE tokenizer; depends on no Atlas crate |
| `atlas-runtime` | Scheduling, ownership and forward execution |
| `atlas-cli` | Command-line front end |
| `atlas-oracle` | Independent scalar oracle; depends on no Atlas crate |
| `atlas-testkit` | Shared test fixtures, used only as a dev-dependency |

`xtask/` holds repository tooling.

## Commands

```bash
cargo check-all          # cargo check --workspace --all-targets
cargo lint               # clippy with warnings denied
cargo test-cpu           # workspace tests, CPU reference backend
cargo test-rocm          # workspace tests with all features (needs ROCm)
cargo xtask check-size   # enforce the 500-line cap on production files
```

Tests that need the real checkpoint or a GPU are `#[ignore]`d. How to run them
is in the runbook below.

## Benchmarks

```bash
atlas-cli bench --checkpoint <dir> --backend rocm --output new.json
atlas-cli bench-compare base.json new.json
```

`bench` builds the runtime once and runs a fixed prompt set (`benchmarks/prompts.txt`,
or `--prompts <file>`) greedily through the same path as `atlas-cli chat`, each prompt
as a fresh single-turn conversation. It prints a table and writes a JSON report with
per-token latencies, time to first token, routing counters and a token digest.
`bench-compare` prints deltas and exits non-zero when the generated tokens differ.
See `docs/runbooks/benchmarks.md`.

## Documentation

* `docs/architecture.md`: how Atlas works, with diagrams.
* `docs/benchmarks.md`: measured speed and how it compares.
* `docs/README.md`: index of runbooks.
* `docs/runbooks/real-deepseek-single-token-runbook.md`: running the real-model
  tests and the release gate.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
