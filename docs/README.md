# Atlas Documentation

`AGENTS.md` is the engineering policy. The documents here describe how Atlas
works and why it has its shape.

## Overview

- [Architecture](architecture.md): crates, the three weight tiers, the life of
  a token, backends and the oracle.
- [Benchmarks](benchmarks.md): measured speed, how it was measured and how
  other published numbers compare.

## Runbooks

- [Real DeepSeek single-token harness runbook](runbooks/real-deepseek-single-token-runbook.md)
- [Benchmarks: `atlas-cli bench` and `bench-compare`](runbooks/benchmarks.md)

## Architecture decisions

- [ADR 0001: Stable logical tensor identity](adr/0001-stable-logical-tensor-identity.md)
- [ADR 0002: Model-owned tensor declarations](adr/0002-model-owned-tensor-declarations.md)
- [ADR 0003: Required and routed weight groups](adr/0003-required-and-routed-weight-groups.md)
- [ADR 0004: Independent residency tier state](adr/0004-independent-residency-tier-state.md)
- [ADR 0005: Packed FP4 physical and logical layouts](adr/0005-packed-fp4-layout.md)
- [ADR 0006: Explicit unsupported MTP scope](adr/0006-explicit-unsupported-mtp-scope.md)
- [ADR 0007: Checkpoint payload and host-buffer ownership](adr/0007-checkpoint-payload-and-host-buffer-ownership.md)
- [ADR 0008: Device memory and atomic device-store ownership](adr/0008-device-memory-and-atomic-device-store-ownership.md)
- [ADR 0009: Embedding execution and device activation ownership](adr/0009-embedding-execution-and-device-activation-ownership.md)
- [ADR 0010: Dense linear execution and trace correlation](adr/0010-dense-linear-execution-and-trace-correlation.md)
- [ADR 0011: Synchronous dense single-token attention prefix](adr/0011-synthetic-attention-prefix.md)
- [ADR 0012: Explicit routing and token-local tier evidence](adr/0012-routing-and-tier-evidence.md)
- [ADR 0013: Synchronous selected-expert execution](adr/0013-selected-expert-execution.md)
- [ADR 0014: Single-token forward coordination](adr/0014-single-token-forward-coordination.md)
- [ADR 0015: DeepSeek-V4 position-0 contracts, numerics policy seam, and backend-resident hyper-connections](adr/0015-deepseek-v4-position-zero-contracts.md)
- [ADR 0016: Workspace layout and test placement](adr/0016-workspace-layout-and-test-placement.md)
- [ADR 0017: KV-cache identity, ownership and lifecycle](adr/0017-kv-cache-ownership.md)
- [ADR 0018: Window-only latent attention past position 0](adr/0018-window-only-latent-attention.md)
- [ADR 0019: Tokenizer crate](adr/0019-tokenizer-crate.md)
- [ADR 0020: Chat terminal interface](adr/0020-chat-terminal-interface.md)
- [ADR 0021: Compressor-only latent attention over sequence state](adr/0021-compressor-only-latent-attention.md)
- [ADR 0022: Indexer and compressor backend operations for ratio-4 latent attention](adr/0022-indexer-backend-operations.md)
- [ADR 0023: Indexed (ratio-4) latent attention in generation](adr/0023-indexed-latent-attention.md)
- [ADR 0024: Weight eviction under capacity pressure](adr/0024-weight-eviction-under-capacity-pressure.md)

Each ADR line 3 is `Status: <value>`, where the value is one of `Proposed`,
`Accepted`, `Superseded by ADR NNNN` or `Deprecated`. Documents dated before
ADR 0016 use the old crate names (`atlas-backends`, `atlas-utils`) and file
paths; they are left as written.
