# Atlas

Atlas is a pure-Rust inference engine for DeepSeek-V4-Flash. It has a ROCm/HIP
backend for AMD GPUs and a scalar CPU reference backend. An independent scalar
oracle that shares no code with the engine is used to check both.

## Status

Atlas executes one full position-0 token of DeepSeek-V4-Flash (input token 0,
43 layers). Under the upstream-QAT numerics policy the CPU reference backend and
ROCm are both bit-identical to the oracle. KV cache and multi-token generation
are not implemented yet; they are planned in Milestone 7 of
`docs/design/atlas-single-token-forward-generation-plan.md`.

## Requirements

* A Rust toolchain at or above the `rust-version` in `Cargo.toml` (1.87).
* For the `rocm` feature only: ROCm with `hipcc`. Without the feature the
  workspace builds and tests on the CPU reference backend alone.
* For the real-model tests only: the DeepSeek-V4-Flash checkpoint at
  `models/DeepSeek-V4-Flash` (about 149 GiB).

## Crates

| Crate | Role |
| --- | --- |
| `atlas-core` | Model plans, identifiers and execution contracts |
| `atlas-checkpoint` | Checkpoint index and payload reading |
| `atlas-models` | Model-family adapters |
| `atlas-backend` | Backend-neutral traits and types |
| `atlas-backend-cpu` | Scalar reference backend |
| `atlas-backend-rocm` | ROCm/HIP backend, native sources and the `rocm` feature |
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

## Documentation

* `docs/README.md`: index of designs, runbooks and architecture decisions.
* `docs/runbooks/real-deepseek-single-token-runbook.md`: running the real-model
  tests and the release gate.
* `docs/adr/0016-workspace-layout-and-test-placement.md`: workspace layout,
  file-size cap and where tests go.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
