# Atlas Documentation

This directory records durable Atlas architecture and implementation decisions.
`AGENTS.md` remains the authoritative engineering policy; these documents
explain why the current foundation has its particular shape.

## Plans and designs

- [Foundation follow-ups design](design/foundation-followups-design.md)
- [Foundation follow-ups implementation plan](design/foundation-followups-plan.md)
- [Single-token forward pass and generation plan](design/atlas-single-token-forward-generation-plan.md)
- [Single-token dense linear design](design/single-token-linear-design.md)
- [Forward-execution progress and continuation](design/single-token-forward-progress.md)
- [Task 6.2: DeepSeek-V4-Flash position-0 contracts plan](design/real-deepseek-position-zero-plan.md)
- [Workspace reorganisation plan (draft; carried out, see ADR 0016)](design/atlas-reorganisation-plan.md)
- [Next steps: gaps to close, comparison, and DeepSeek-V4.1-Flash-1017](design/atlas-next-steps.md)
- [Cleanup plan: defects, honest surface, backend and residency seams](design/atlas-cleanup-plan.md)

## Runbooks

- [Real DeepSeek single-token harness runbook](runbooks/real-deepseek-single-token-runbook.md)
- [Benchmarks: `atlas-cli bench` and `bench-compare`](runbooks/benchmarks.md)

## Research & Long-Term Architecture

- [Maintainer architectural roadmap, master bibliography, and Milestone 6.2 rulings](research/atlas-maintainer-roadmap-and-m6-decisions.md)
- [Architecture review, workstation roofline, and 2025–2026 ROCm/Linux techniques](research/atlas-research-and-optimization-techniques.md)
- [Cross-backend architecture (Apple Silicon, CUDA, Unified APUs) and niche techniques](research/atlas-cross-backend-and-niche-techniques.md)
- [Sparse-MoE architecture physics, multi-tier caching, and split execution](research/atlas-moe-caching-and-split-execution.md)
- [Research review: cache policy, MoE offloading and Rust storage I/O against the local documents](research/atlas-research-review.md)
  - Sources: [cache policy](research/atlas-research-cache-policy-sources.md),
    [MoE offloading](research/atlas-research-moe-offloading-sources.md),
    [Rust storage I/O](research/atlas-research-rust-storage-io-sources.md)
- [Optimization review: ranked per-token latency candidates at 338 ms](research/atlas-optimizations-review.md)
  - [Raw hunter findings](research/atlas-optimization-hunt-raw-findings.md)
- [General performance techniques: 93 techniques judged against this runtime](research/atlas-general-performance-techniques.md)
  - [Raw research notes](research/atlas-general-performance-techniques-raw.md)
- [Competitive position: speed and features against comparable systems](research/atlas-competitive-position.md)
  - Sources: [mainstream runtimes](research/comparison-mainstream-runtimes.md),
    [expert-aware systems](research/comparison-expert-aware-systems.md),
    [AMD and Rust engines](research/comparison-amd-and-rust-engines.md)
- [DeepSeek-V4.1-Flash facts (unverified researcher notes)](research/model-deepseek-v4-1-facts.md)
- [Architecture review: the ten worst structural problems and the seams for a second backend or model](research/architecture-review.md)
- [Deep code review: confirmed defects, duplication and leftovers](research/deep-code-review.md)
  - Audits: [backend neutrality](research/cleanup-audit-backend-neutrality.md),
    [model specificity](research/cleanup-audit-model-specificity.md),
    [code quality](research/cleanup-audit-code-quality.md)
- [Device allocation pool patch (measured, no gain, not applied)](research/atlas-allocation-pool.patch)

## Implementation briefs

[`briefs/`](briefs/) holds the briefs handed to implementers, one per task.
They record the design as specified at the time and are left as written.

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

Future documentation should link from this index and keep model-specific facts
inside the relevant adapter documentation.
