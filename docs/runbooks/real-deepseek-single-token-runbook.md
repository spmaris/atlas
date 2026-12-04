# Real DeepSeek-V4-Flash Single-Token Harness Runbook

## Purpose and non-claims

`crates/atlas-runtime/tests/real_deepseek/forward.rs` is the explicit, ignored
real-model harness for Milestone 6 (Task 6.1). It loads the local
DeepSeek-V4-Flash config, checkpoint index and `ModelPlan`, audits the plan
against the runtime's executable contracts, and only then attempts one
single-token forward pass on ROCm.

Non-claims:

- Since Task 6.2.9 the harness completes one real token (position 0, input token
  0, `NoneF32`) on all 43 layers: finite logits, a deterministic selected token,
  equal to the independent oracle's. That is a statement about this one token under
  the F32 numerics policy. It is not general inference: no prompt, no position > 0
  (Milestone 7). Since Task 6.2.10 the same single token also runs under the upstream-QAT
  numerics policy (`QuantizedInputPolicy::DynamicBlockFp8Ue8m0`), and there the CPU
  reference and ROCm are both bit-identical to the oracle's `NumericsMode::UpstreamQat`
  (see "Upstream QAT run (Task 6.2.10)").
- Nothing here is a performance claim. Times are printed as evidence only.
- Since Task 6.2.8 the audit reports zero contract gaps. Before 6.2.8 it was RED by
  design: it reported the first unsupported real-model contract as a typed error.
  Since 6.2.9 the capacities are derived from the plan (see "Capacity sizing
  (Task 6.2.9)") and the full forward runs.

## Prerequisites

- Checkpoint at `models/DeepSeek-V4-Flash` relative to the repository root
  (resolved as `CARGO_MANIFEST_DIR/../../models/DeepSeek-V4-Flash`, the same
  convention as `tests/real_deepseek/embedding.rs`). It is about 149 GiB. The full-run
  harness uses this path for the plan and for the oracle alike, so it does not need
  `ATLAS_DEEPSEEK_V4_ROOT` (the older single-layer real tests do).
- A ROCm device at ordinal 0 (`ATLAS_ROCM_TEST_ORDINAL`, default 0) for the ROCm tests.
- About 12 GiB of free system memory for the ROCm run, and about 25 GiB for the CPU
  run (host store plus the host-backed reference "device" weights). The harness reads
  `MemAvailable` from `/proc/meminfo` and refuses with a typed error when the
  requirement does not fit.
- Build with `--all-features` (enables `atlas-runtime/rocm`). Without the `rocm`
  feature only the CPU full-run test and the synthetic audit tests are compiled.
- Run in `--release`: the CPU reference and the oracle are scalar code.

## Commands

Compile only:

```bash
cargo test -p atlas-runtime --test real_deepseek --all-features --no-run
```

Full ROCm run (twice, for determinism) and comparison with the oracle:

```bash
ATLAS_ROCM_TEST_ORDINAL=0 cargo test --release -p atlas-runtime --test real_deepseek --all-features real_deepseek_single_token_forward -- --ignored --nocapture
```

Exactness of the derived capacities (runs the forward with no headroom, then with
each store one unit short; four full runs):

```bash
ATLAS_ROCM_TEST_ORDINAL=0 cargo test --release -p atlas-runtime --test real_deepseek --all-features real_deepseek_capacity_requirement_is_exact -- --ignored --nocapture
```

Full CPU reference run, bit for bit against the oracle (`ReferenceDeviceMemory`, no GPU
needed; about a minute):

```bash
cargo test --release -p atlas-runtime --test real_deepseek real_deepseek_cpu_reference_forward -- --ignored --nocapture
```

Upstream QAT (Task 6.2.10): the same three runs with the quantizing policy declared on the plan and
the oracle in `NumericsMode::UpstreamQat`:

```bash
ATLAS_ROCM_TEST_ORDINAL=0 cargo test --release -p atlas-runtime --test real_deepseek --all-features real_deepseek_qat_single_token_forward -- --ignored --nocapture
ATLAS_ROCM_TEST_ORDINAL=0 cargo test --release -p atlas-runtime --test real_deepseek --all-features real_deepseek_qat_capacity_requirement_is_exact -- --ignored --nocapture
cargo test --release -p atlas-runtime --test real_deepseek real_deepseek_qat_cpu_reference_forward -- --ignored --nocapture
```

The per-family real-layer QAT checks (layer 0 hyper-connection, attention on layers 0, 2 and 3,
routing on layers 0, 3 and 42, MoE with the shared expert on layers 0 and 3 with the routing
pinned to the oracle's selection) are the `*_upstream_qat_oracle_*` tests in the
`hyper_connection`, `latent_attention`, `routing` and `moe` modules of the `real_deepseek`
binary. This command selects those four tests (the filter must not include "matches_the": the
MoE test is named `..._match_the_upstream_qat_oracle_on_cpu_and_rocm`):

```bash
ATLAS_DEEPSEEK_V4_ROOT=$PWD/models/DeepSeek-V4-Flash cargo test --release -p atlas-runtime --test real_deepseek --features rocm upstream_qat_oracle_on_cpu_and_rocm -- --ignored --test-threads=1
```

Run the ignored tests of this target one at a time (`-- --ignored --test-threads=1`)
when running them together: the CPU run holds about 25 GiB.

Release gate: the full sweep over the whole workspace. Any change that touches the runtime,
a backend or HIP code must pass it with the fingerprints below unchanged.

```bash
ATLAS_ROCM_TEST_ORDINAL=0 ATLAS_DEEPSEEK_V4_ROOT=$PWD/models/DeepSeek-V4-Flash cargo test --workspace --all-features --release --no-fail-fast -- --ignored --test-threads=1 --nocapture
```

Warning: `--ignored` without a filter runs every ignored test in the workspace, including the
tests with the largest memory use (the CPU full runs hold about 25 GiB). Run it only on a
machine that meets the prerequisites.

The forward tests print `logits_fnv1a64`, the FNV-1a 64-bit hash of the 129280 token-0 logits
(`print_evidence` in `crates/atlas-runtime/tests/real_deepseek/forward.rs`). The expected values:

| Run | `logits_fnv1a64` |
| --- | --- |
| QAT (ROCm and CPU, bit-identical) | `a58260a5e4963486` |
| F32 ROCm | `87d542fb5be1796f` |
| F32 CPU | `06bf66823f201e7e` |

Input: literal `TokenId` 0 (valid in any vocabulary), `ExecutionTraceId` 6001,
position 0.

## How the harness is ordered

1. Check the checkpoint root exists (typed `CheckpointUnavailable`).
2. Parse `config.json`, open the index, build the plan (typed errors).
3. `audit_contracts(plan, checkpoint)` enumerates every operation in order
   without stopping early, plus a generic unbound-tensor check, and prints a
   summary. The audit contains no model-name logic.
4. If any gap exists, the test fails with `HarnessError::ContractGap(first)`
   BEFORE a `Runtime` is created or any device is touched. This matters because
   the runtime only rejects `Unsupported` plans at execution time, after it
   has staged attention weights.
5. `capacity_requirement(plan)` derives the three store capacities (next section);
   the harness prints them, applies the headroom rule and refuses, typed and
   path-free, when the device total or the available system memory is too small.
6. Only then `Runtime::new` and `execute_single_token_forward`, a finiteness check
   on the logits and invariants on the stores (resident bytes equal the derived
   requirement, only the logits remain as an activation, the selection is the argmax,
   every selected expert is accounted for).
7. The oracle (`NumericsMode::F32`, token 0, all 43 layers) runs over the same
   checkpoint and the logits, selected token and per-layer routing are compared.

## Capacity sizing (Task 6.2.9)

Derived from the `ModelPlan` alone (`capacity_requirement` in the harness); nothing is a
magic number. There is no eviction policy (maintainer decision, Option A; eviction is
Milestone 8), so the stores keep everything one token stages.

- **Host bytes = device weight bytes** =
  `sum over every required (non-routed) weight group of its stored bytes`
  `+ sum over each SparseExperts operation of its max_active largest candidate groups`.
  Stored bytes of a tensor are `ceil(elements * bits / 8)` (the rule of
  `runtime.rs::stored_byte_len`); a group is the sum of its tensors. All 256 candidates
  of every layer are the same size (the harness asserts it and reports
  `uniform_candidates`); the "top `max_active`" rule would be the correct sum even if
  they were not.
- **Device accounting (ADR 0008).** The device store reserves the same group total as the
  host store (`ExpectedWeightGroup::byte_len`) and the runtime allocates one buffer per
  tensor of exactly its stored length. The store applies no alignment or per-allocation
  padding, so the device figure is exact in store accounting. Whatever the HIP driver
  pads inside a physical allocation is outside the store; the device-total check (24 GiB
  card against 11.5 GiB) has the margin for it, and `Runtime::new` also refuses a
  device capacity above the reported total.
- **Activation bytes** = the largest live activation set over the forward. Every
  activation is F32 and accounted by exact bytes; a reservation is admitted while
  `resident + bytes <= capacity`, so the peak is the maximum, over reservations, of the
  live set plus the new activation, following the coordinator's slot model. With
  `S` streams, hidden `D`, `C` hyper-connection coefficients (`2S + S^2`), vocabulary `V`:
  embedding `S*D`; `StreamMix` `S*D + C + 2D`; attention `S*D + C + D + max(R, 2R, R+Q,
  2Q, 2Q, Q+K, Q+2K, Q+2K, 2Q+K, 2Q, Q+L, L+D)` (`R` query rank, `Q = heads*head_dim`,
  `K` head dimension, `L` latent width); routing `S*D + C + D + E`; experts
  `S*D + C + D + max(D + 3I, 2D + I, 3D)`; `StreamCombine` `2*S*D + C + D`; collapse
  `S*D + D`; final norm `2D`; LM head `D + V`. For this model the peak is the LM head:
  `(4096 + 129280) * 4 = 533504` bytes (the logits `517120` bytes stay resident at the
  end). The formula is exact, not just sufficient: it was checked against real runs with
  a negative control (below) and on the oracle's tiny real-layout checkpoint, where the
  attention or expert operations are the peak.
- **Headroom rule.** `capacity = required + required / 50 + 1 MiB` (2 percent plus one
  MiB) for each of the three stores. Accounting is exact, so the headroom is slack and
  never a substitute for the derivation; the exactness test runs with none.

Numbers for this checkpoint (305 operations):

```text
non_routed_weight_bytes   8845959388   (embedding, 43 x attention, hc, router, shared expert, head, norm)
routed_selection_bytes    3449290752   (258 selected experts x 13369344 bytes; 43 layers x top-6)
host_bytes = device_weight_bytes = 12295250140   (11.45 GiB)
activation_bytes          533504       (peak: LanguageModelHead, operation 304)
set with headroom   host 12542203718   device 12542203718   activation 1592750
```

Physical limits asserted before the run: device weights + activations (12543796468)
against the device total memory (25753026560, query of the selected device), and, for
ROCm, host capacity against `MemAvailable` (50251108352 at the time; the CPU run
requires host + reference device + activations to fit).

## Observed output (Task 6.2.9, full real token)

Both backends complete all 43 layers. Path-free evidence of the recorded runs (RX 7900
XTX gfx1100, ordinal 0; times are evidence, not performance claims):

```text
contract gaps: 0 total
run 1: input_token=0 selected_token=5 logits=129280 logits_min=-3.0505247e1 logits_max=1.6711752e1 logits_fnv1a64=87d542fb5be1796f
run 1: top5=[(5, 1.6711752e1), (1897, 1.561395e1), (201, 1.5545137e1), (372, 1.5433719e1), (7249, 1.5340537e1)]
run 1: selected_experts=258 executed_experts=258 storage_hits=258 ram_hits=0 vram_hits=0 checkpoint_bytes=12295250140 h2d_bytes=12295250140
run 1: resident host_bytes=12295250140 device_weight_bytes=12295250140 activation_bytes=517120 quarantined_bytes=0
run 1: times_ms runtime_new=35 forward=7850 logits_read=0 preparation=3344 execution=9 synchronization=4484
run 2: (identical token, top 5, logits hash and counters) forward=6466 preparation=2244 execution=6 synchronization=4203
determinism: two runs, logits bit-identical=true
```

- Index and plan build 307 ms. The second run builds a fresh `Runtime` over a fresh device
  memory in the same process (the page cache is warm, hence the shorter preparation).
- The tier hit counters classify the selected routed experts only (`TokenExecution::selected`
  adds one hit per selection, by the tier it was found in); required groups are not counted.
  All 258 selections were storage loads: `ram_hits` and `vram_hits` are 0 because every
  expert group is touched once at position 0. `checkpoint_bytes` and `h2d_bytes` count
  every staged group (12295250140, equal to the derived requirement).
- The summary carries counts only, so the per-layer routing selection is read from the
  host store: only selected routed groups are staged and nothing is evicted, so the set of
  resident `Expert { layer, expert }` groups per layer is the selection. The count (258 =
  43 x 6) equals `selected_expert_count` and `executed_expert_count`.

Comparison with the independent oracle (`NumericsMode::F32`, token 0, 43 layers, oracle
time 6.3 s):

```text
cpu_vs_oracle:  selected token 5 == 5; logits=129280 bit_mismatches=0 max_abs=0 max_rel=0 max_ulp=0; top5 5/5 same order
                routing: 43 layers compared, 0 layers with a different selection
rocm_vs_oracle: selected token 5 == 5; logits=129280 bit_mismatches=115725 max_abs=7.63e-6 max_rel=1.21e-2
                max_ulp=196608 max_scaled(|d|/(1+|ref|))=3.68e-6; top5 5/5 same order
                routing: 43 layers compared, 0 layers with a different selection (ROUTING IDENTICAL)
```

- CPU reference: bit-identical logits and the same token; the forward took 44.4 s (whole
  test 51.8 s including the oracle), so the CPU run is cheap enough to keep as its own
  ignored test (`cpu_reference::real_deepseek_cpu_reference_forward_matches_the_oracle`).
- ROCm: 89.5 percent of the logits differ in some low bit (the GPU `expf` in SiLU and the
  sink), the largest absolute difference is 7.6e-6 on logits up to 16.7, and the huge
  `max_ulp` and `max_rel` belong to logits near zero. The asserted tolerance is the
  repository's `1e-5 * (1 + |reference|)`; the measured worst scaled difference is
  3.7e-6. Because no layer's selection differs, the test also asserts token equality; had
  a routing flip occurred the harness would print the first flipped layer and assert
  neither token equality nor the tolerance (neither is justified after a flip).
- Exactness of the capacities (`real_deepseek_capacity_requirement_is_exact`, ROCm):
  with the exact requirement and no headroom the forward completes with host and device
  resident bytes equal to the requirement; with the activation capacity 4 bytes short,
  the host 1 byte short and the device 1 byte short, the forward fails with the matching
  typed capacity class each time.

Not covered: the 6.2.9 plan text asks for a stage-by-stage comparison. Hidden states are
retired at last use, so a full run exposes only the logits and the counters; the
comparison per layer is limited to the routing ids (43 layers). The earlier sub-tasks
compared individual stages (embedding, hyper-connection, attention, routing, MoE) on
real layers against the oracle's intermediate stages.

## Upstream QAT run (Task 6.2.10)

The plan declares `QuantizedInputPolicy::DynamicBlockFp8Ue8m0` (1x128 activation blocks, 1x64 KV
non-RoPE blocks, BF16 outputs); the runtime reads it from the plan and passes it to the backends
as data. Recorded runs (RX 7900 XTX gfx1100, ordinal 0, release, token 0, 43 layers; times are
evidence, not performance claims):

```text
contract gaps: 0 total
capacity: required host_bytes=12295250140 device_weight_bytes=12295250140 activation_bytes=533504 (peak operation 304)
run 1: input_token=0 selected_token=5 logits=129280 logits_min=-3.0566883e1 logits_max=1.6766663e1 logits_fnv1a64=a58260a5e4963486
run 1: top5=[(5, 1.6766663e1), (1897, 1.5639333e1), (201, 1.5599507e1), (372, 1.5449984e1), (7249, 1.5322541e1)]
run 1: selected_experts=258 executed_experts=258 ... resident activation_bytes=517120 quarantined_bytes=0
run 1: times_ms forward=7923   (run 2 forward=6409)
determinism: two runs, logits bit-identical=true
f32_vs_qat (oracle modes): f32_token=5 qat_token=5 layers_with_different_selection=17 first_differing_layer=Some(5)
rocm_vs_oracle: oracle_selected_token=5 atlas_selected_token=5
rocm_vs_oracle: logits=129280 bit_mismatches=0 max_abs=0e0 max_ulp=0 top5 5/5 same order
rocm_vs_oracle: routing layers_compared=43 layers_with_different_selection=0 (ROUTING IDENTICAL)
cpu_vs_oracle:  logits=129280 bit_mismatches=0 max_abs=0e0 max_ulp=0 top5 5/5 same order (same logits hash a58260a5e4963486)
                routing: 43 layers compared, 0 layers with a different selection; CPU forward 41.4 s
```

- Both the CPU reference and ROCm are bit-identical to `NumericsMode::UpstreamQat` on every one of
  the 129280 logits and select the same experts in all 43 layers. The ROCm run did not need its
  tolerance: the BF16 rounding after every operation absorbs the last-bit difference of the GPU
  `expf` that makes the F32 run differ in 115725 logits. The harness still carries the documented
  `1e-5 * (1 + |ref|)` bound for the ROCm comparison and asserts token equality only when the
  routing is identical.
- The two oracle modes differ: the F32 and QAT logits are different vectors (logits max 16.7117 vs
  16.7667), 17 of the 43 layers select a different expert set (first at layer 5), and both modes
  select token 5 here. The token therefore does not discriminate the two policies on this input:
  the bit-exact logits and the per-layer routing do.
- The activation model accounts for the quantized rows (`n + n / block` floats beside their
  source): the real model's peak stays the LM head (533504 bytes), so the exact requirement is the
  same; on the tiny real-layout checkpoint the attention and expert operations set the peak and the
  QAT model is exact there (the exact requirement fits, one `f32` less does not). Replacing the
  QAT terms by the F32 model makes that test fail (RED evidence in the 6.2.10 report).
- The two real-layer checks per family use the oracle's own stage inputs under
  `UpstreamQat`: hyper-connection layer 0 (`hc_pre`, site norm, coefficients, `hc_post`,
  `hc_head`: 0 mismatches on CPU and ROCm), attention layers 0, 2 and 3 (`q`, `kv`, `attn_out` and
  every stage in between, 0 mismatches on CPU and ROCm, including the runtime path), routing layers
  0, 3 and 42 (router logits and decisions, 0 mismatches) and MoE layers 0 and 3 with the shared
  expert (shared expert and combined output, 0 mismatches on CPU and ROCm, routing pinned to the
  oracle's ids and weights).

## Observed output (Task 6.2.8, 305-operation plan; superseded by 6.2.9 above)

Kept for the record: the placeholder-capacity failure that Task 6.2.9 resolved.
The adapter now emits the position-0 contracts (1 Embedding + 43 layers x 7
operations + StreamCollapse, FinalNormalization, LanguageModelHead = 305
operations, 4 residual streams, `NoneF32`). The audit reaches zero gaps and the
harness proceeds into the device stage with the placeholder capacities:

```text
contract gaps: 0 total

thread 'real::real_deepseek_single_token_forward' panicked at ...
forward pass failed: host weight store capacity exhausted (placeholder capacity; sized by Task 6.2.9)
test result: FAILED. 0 passed; 1 failed; ... finished in ~6-7s
```

- `UnboundCheckpointTensors`: 0 (every non-MTP tensor is bound; `mtp.` is
  excluded). No other gap kind fires.
- `Runtime::new` succeeds (plan, stream topology, numerics policy and device
  setup are accepted), so the stage that fails is `execute_single_token_forward`.
- The forward stages real weights through about 31 layers on the RX 7900 XTX
  (gfx1100) and then stops with `RuntimeError::InsufficientHostCapacity`: group
  `Expert { layer: 31, expert: 179 }` (operation 223, `SparseExperts` layer 31,
  required by the routed selection) needs 13369344 bytes and 10517504 bytes of the
  8 GiB placeholder host store remain. The numbers were read once from the typed
  error with a temporary local diagnostic; the harness itself withholds details
  (path policy below) and reports only the capacity class.
- This is a capacity failure, not a contract defect: the host store retains every
  staged group and the placeholder 8 GiB is exhausted after roughly 270 MB per
  layer. Sizing it (and the 16 GiB device and 64 MiB activation placeholders) is
  Task 6.2.9.

Rules that no longer fire on the DeepSeek plan:

- `UnconsumedFeedForwardAuxiliary`: the adapter no longer emits a
  `FeedForwardAuxiliary` group. The `hc_ffn_*` and `ffn_norm` tensors live in the
  `HyperConnection { layer, FeedForward }` group consumed by `StreamMix`. The rule
  stays in the generic audit.
- `WeightGroupMemberMismatch`: the LM-head group is `head.weight` only; `hc_head_*`
  moved to the `StreamCollapse` group.
- `UnexecutedSharedExpert`: each `ExpertPlan` declares its `SharedExpert` group.
- `UnsupportedAttention` / `UnsupportedRouting` / `UnsupportedNormalization`: the
  adapter emits `LatentSink` attention, `Scored` or `Hashed` routing and an `Rms`
  final normalization. The audit treats `LatentSink`, `Scored` and `Hashed` as
  executable.

A non-ignored test builds the production adapter's plan over the independent
oracle's tiny real-layout checkpoint and asserts the same audit reports zero
gaps without the real checkpoint.

## Historical RED output (Task 6.2.0, 175-operation plan)

Kept for the record. The plan below was the pre-6.2.8 adapter output.

```text
contract gaps: 174 total
  UnconsumedFeedForwardAuxiliary: 43   (operations 3, 7, 11, ... = SparseExperts layers 0..42)
  UnexecutedSharedExpert: 43           (operations 3, 7, 11, ... = SparseExperts layers 0..42)
  UnsupportedAttention: 43             (operations 1, 5, 9, ... = Attention layers 0..42)
  UnsupportedNormalization: 1          (operation 173, FinalNormalization)
  UnsupportedRouting: 43               (operations 2, 6, 10, ... = Routing layers 0..42)
  WeightGroupMemberMismatch: 1         (operation 174, LanguageModelHead: 4 tensors)
real-model contract gap [UnsupportedAttention]: operation 1 (Attention layer 0) has no executable attention contract
```

- `UnconsumedFeedForwardAuxiliary` fires on every SparseExperts operation whose
  required groups include a `FeedForwardAuxiliary` group; this rule catches the
  per-layer hyper-connection FFN tensors (`hc_ffn_*`) bound in that group, which
  a plain residual would otherwise skip silently.

- `UnsupportedNumericsPolicy` is a plan-level gap, reported before every
  operation gap. It mirrors `Runtime::new`, which rejects a quantizing policy with
  `RuntimeError::UnsupportedQuantizedInputPolicy` before any staging when the activation block is
  not the 128-wide FP8 weight scale block or the plan holds a dense attention or a plain
  residual add (no quantized arithmetic is defined for them). The DeepSeek plan declares
  `NoneF32` by default and the upstream-QAT policy is executable (Task 6.2.10), so it does not
  fire (count 0).
- `WeightGroupMemberMismatch` fires on an Embedding or LanguageModelHead
  operation whose required group is not exactly one `TensorRole::Weight`
  tensor, the current runtime contract (embedding path in `runtime.rs`,
  `linear_execution.rs`). It catches the DeepSeek LM head group, which holds
  `head.weight` plus `hc_head_fn/base/scale` (4 tensors).
- `UnboundCheckpointTensors`: 0. The DeepSeek adapter already binds every
  non-MTP checkpoint tensor (hyper-connection, attention-sink, compressor,
  indexer and `tid2eid` tensors included, as auxiliary members) and excludes
  the `mtp.` namespace. The gaps are therefore missing execution semantics,
  not missing tensor bindings.
- `MissingExpertPlan`: 0.

## Path policy

No filesystem path appears in `HarnessError` Display or Debug, in the printed
summary, or in the panic message. `CheckpointError` and `RuntimeError` (via its
`Checkpoint` variant) embed `PathBuf`s, so the harness reduces them to static
reason strings. The wrapped `ModelError`, `BackendError` and
`serde_json::Error` were checked to be path-free; config read failures keep
only the `io::ErrorKind`. A non-ignored test asserts the Display of every
variant contains no `/`.

## Known contract gaps for Task 6.2

All items below come from reading `models/DeepSeek-V4-Flash/inference/model.py`
and `kernel.py`. None was executed or verified numerically.

Attention (`model.py:484-543`, `kernel.py:277-352`):

- Multi-query attention with one 512-dimensional latent `kv` (`wkv` then
  `kv_norm`) used as both K and V (`model.py:502-503`, `528`).
- `q = q_norm(wq_a(x))`, then `wq_b`, then a weightless per-head RMS
  normalization of q (`model.py:496-498`). RoPE on the last 64 dims of q and
  kv (`model.py:499`, `504`); identity at position 0. The inverse RoPE on the
  output (`model.py:535`) is also identity there.
- Attention sink: scores are scaled by `512^-0.5` (`kernel.py:285-286`) and
  `exp(attn_sink - max)` is added to the softmax denominator
  (`kernel.py:346`). With a single key at position 0 this gives
  `o_h = kv * sigmoid(s_h - sink_h)`, `s_h = 512^-0.5 * q_h . kv`.
- Output projection: grouped `wo_a` (8 groups, `einsum "bsgd,grd->bsgr"`) then
  `wo_b` (`model.py:537-542`).
- Compressor and indexer (`model.py:279-433`, layers with a nonzero compress
  ratio): by code reading they produce no compressed entries at position 0, so
  attention reduces to the single window entry. Unverified.
- KV non-rope dims are FP8 fake-quantized in blocks of 64 (`model.py:505-506`).

Routing and experts (`model.py:546-645`):

- Hash routing on layers 0-2 via `tid2eid[input_ids]` (`model.py:559`,
  `576-577`); the checkpoint stores `tid2eid` as I64 while `model.py:559`
  declares an int32 parameter.
- `sqrtsoftplus` scoring (`model.py:571-572`); the bias shifts selection only
  (`model.py:573-577`); weights are gathered from the unbiased scores,
  normalized to sum 1, then multiplied by `route_scale` (1.5,
  `routed_scaling_factor` in config.json) (`model.py:578-583`). No group routing.
- Shared FP8 expert whose output is added to the routed sum
  (`model.py:643`). The runtime executes only selected routed experts today.
- SwiGLU clamp: up to +/-10, gate max 10 (`model.py:596-602`).

Block structure (`model.py:647-700`, `802-808`):

- Hyper-connections with 4 streams: `hc_pre` / `hc_post` with Sinkhorn
  (20 iterations, `kernel.py:371-440`, `model.py:673-686`) around attention and
  FFN, on `layers.N.hc_attn_*` / `hc_ffn_*`. The embedding is repeated across
  the 4 streams first (`model.py:805`).
- Final: `hc_head` (sigmoid mix, `model.py:728-735`), then final RMSNorm
  (eps 1e-6, `model.py:183-197`), then an fp32 head (`model.py:715-716`).

Numerics (implemented by Task 6.2.10 under `DynamicBlockFp8Ue8m0`):

- FP8 dynamic activation quantization per 1x128 block (E8M0 scale) before
  FP8/FP4 linears (`model.py:108-118`, `kernel.py:105-127`), and BF16 rounding
  after linears (`model.py:25-32`, `151-153`).

## Evidence and assertions of Task 6.3

Each of the four full-token tests now also runs the 305-operation plan one scheduler
action at a time on a fresh runtime (`forward/stepped.rs`), built only after the single-call
runtime of the run was dropped, and reads back selected stages. Layers are early, middle and
final (`selected_layers`: 0, 21, 42). Accounting and comparison live in `forward/consistency.rs`.

Printed lines (label `run 1`, `run 2`, `cpu run`, then `rocm_stepped` / `cpu_stepped`):

- `bytes checkpoint=A/B h2d=A/B ... (done/attempted)`, `device=DeviceId {..} cleanup=.. failed=..`
  and a `nanoseconds` line: the summary's byte, device and exact phase-time fields.
- `accounting routed_bytes=.. non_routed_bytes=.. total=..`
- `stage <name> elements bit_mismatches max_abs max_scaled asserted=<bool>` for `embed`,
  `layer_{0,21,42}_{attn_norm,attn_out,ffn_norm,ffn_out,hc_attn_post,hc_ffn_post}`, `hc_head`,
  `final_norm` and `logits`, against the oracle stage of the same name.
- `routing layer L rank_order_equal weight_max_abs score_max_abs bit_mismatches` for the
  selected layers: the runtime's ranked decision against the oracle's ids, scores and weights.
- `stepped staging summary_checkpoint_bytes direct_host_bytes direct_device_bytes direct_groups`.

Asserted (all four tests, cold runtime at position 0):

- Tier counts: every selected expert is a storage hit (`ram_hits == vram_hits == 0`). Only
  routed experts are counted: `TokenExecution::selected` in
  `crates/atlas-runtime/src/observability.rs` adds one hit per `WeightSource`.
- Bytes: `checkpoint_bytes == checkpoint_bytes_attempted == h2d_bytes == h2d_bytes_attempted ==`
  routed experts' stored bytes (258 x 13369344 = 3449290752) plus every non-routed group the
  operations require (8845959388) = 12295250140, each staged once. Checkpoint bytes accumulate
  each tensor's stored length in `crates/atlas-runtime/src/runtime/host_residency.rs:139-175`,
  H2D bytes in `crates/atlas-runtime/src/runtime/device_residency.rs:212-246`; stored length is
  `ceil(elements * bits / 8)` (`tensor_stored_bytes`). `h2d_bytes_uncertain == 0`; logits
  readback bytes are `129280 * 4` attempted and done; no saturation; `cleanup == Released`
  (the routing step releases its scratch, `token_routing.rs:46`); the reported device id is the
  requested one (ROCm ordinal 0) or the CPU backend.
- Stepped run: logits bit-identical to the single-call run, same routing, same tier counts.
  The runtime records preparation only inside its private driver and the routing step, so in
  the stepped walk the summary covers routing, the routed experts and the router/shared groups
  prepared inside the routing step (4640322048 bytes), and the walk's own staging of the other
  133 groups (7654928092 bytes, each checked against the plan's stored bytes) is tallied from
  the `HostLoaded`/`DeviceLoaded` outcomes. Their sum is the full run's 12295250140.
- Stages and router values against the oracle: CPU (both numerics) and ROCm QAT are
  bit-exact in every captured stage (0 mismatches in all 25 stages). ROCm F32 is not
  bit-exact (GPU `expf`, BF16 rounding flips): logits within `1e-5 * (1 + |ref|)` (measured
  3.7e-6) and hidden-state stages within `1e-3 * (1 + |ref|)` (measured worst
  `layer_42_hc_ffn_post` 4.6e-4; `layer_0` stages are within 1.5e-6).
- ROCm F32 flip rule: stages are asserted only where routing matched the oracle. With no
  routing flip every stage is asserted; with a first flip at layer F, the stages of layers
  before F, `embed`, and in layer F the stages before its routing (`attn_norm`, `attn_out`,
  `hc_attn_post`, `ffn_norm`) are asserted, everything later is printed with `asserted=false`
  (`stage_asserted`; unit-tested). The token-0 run has no flip.

Not covered: `*_pre` stages and the shared expert alone (not observable through the runtime's
public outputs); per-layer comparison of layers other than the three selected ones.

Still open:

- Plan geometry: weight-group count and peak group bytes are not printed (the
  per-operation activation peak and the weight totals are).
- Per-stage timings below the phase level (index and plan are one figure; staging and
  execution are the summary's preparation, execution and synchronization sums).
- A cold-cache (first read from NVMe) run is not recorded separately: the recorded
  runs read through a warm page cache.

## Warm token measurement

`crates/atlas-runtime/tests/real_deepseek/warm.rs` (ignored tests `warm_token_rocm_f32`,
`warm_token_cpu_f32`) runs token 0 at position 0 repeatedly in ONE `Runtime`, so runs 2 and
later start with the weights resident. Each run's logits are read, fingerprinted and evicted
before the next (the activation store holds one token). Command (the filter `warm` selects both;
the CPU test adds about 80 s):

```bash
ATLAS_ROCM_TEST_ORDINAL=0 ATLAS_DEEPSEEK_V4_ROOT=$PWD/models/DeepSeek-V4-Flash cargo test -p atlas-runtime --all-features --release --test real_deepseek -- --ignored warm --test-threads=1 --nocapture
```

Measured (2026-12-02, gfx1100, `NoneF32`, page cache warm from earlier runs; not performance
claims). ROCm: runs 1 to 3 are token 0, run 4 is token 1. Times in ms from `TokenSummary`:

| run | wall | storage/RAM/VRAM hits | H2D bytes | prep | exec | sync |
|---|---|---|---|---|---|---|
| rocm 1 (cold) | 7235 to 7382 | 258/0/0 | 12,295,250,140 | 2784 to 2875 | 9 to 10 | 4415 to 4481 |
| rocm 2 (warm) | 4128 to 4146 | 0/0/258 | 0 | 0 | 4 to 5 | 4112 to 4128 |
| rocm 3 (warm) | 4132 to 4149 | 0/0/258 | 0 | 0 | 5 | 4115 to 4132 |
| rocm 4 (token 1) | 5278 to 6645 | 227/0/31 | 3,034,841,088 | 975 to 2057 | 6 | 4281 to 4566 |
| cpu 1 (cold) | 42114 | 258/0/0 | 12,295,250,140 | 4119 | 37980 | 0 |
| cpu 2 (warm) | 37347 | 0/0/258 | 0 | 0 | 37337 | 0 |

Ranges are two separate ROCm processes. Warm runs 2 and 3 are bit-identical to run 1
(`87d542fb5be1796f` ROCm, `06bf66823f201e7e` CPU, selected token 5). Resident device bytes stay
12,295,250,140 across runs 1 to 3 (15,330,091,228 after run 4). Run 4's selected token is 294,
`ce278e9294d3e8c3`.

Reading: weights stay resident; nothing evicts them (eviction is explicit only,
`runtime/eviction.rs`), so a repeated token reads no checkpoint and uploads nothing. The warm ROCm
token is about 4.1 s, essentially all in `synchronization` (waiting for the queued GPU work;
`execution` is only the enqueue), with about 11 to 16 ms of unaccounted host time. The cold
token's extra is `preparation` (checkpoint read plus H2D) of about 2.8 s here with a warm page
cache. The earlier cold figure of about 28 s was with a cold page cache. A different token
re-reads and uploads only its new experts (227 of 258 groups missed).

Caveats: position 0 only (the real model refuses position > 0); the same token keeps its routed
experts resident, the best case; token 1 is one arbitrary different token, not a hit-rate
estimate. The stores never evict, so the ROCm test gives the stores one extra token's routed
bytes (3,449,290,752 per store) of capacity; with the one-token derivation run 4 is refused with
`InsufficientHostCapacity` (group 968, required 13,369,344, available 6,305,386).

## Preparation stage timers

`preparation_nanoseconds` (wall time of weight preparation, device synchronization excluded) is
split into six measurement-only sub-timers, on `PreparationMeasurements`, `TokenSummary`, and the
`selected weight resolution` and `token routing summary` events under the same names. They never
change what is read, allocated or copied. For `atlas-cli chat`, these events need
`--log-level info`, because chat logs only warnings and errors by default.

| field | meaning |
|---|---|
| `payload_allocation_nanoseconds` | allocating and zero-filling host payload buffers |
| `payload_read_nanoseconds` | the positioned-read loop of checkpoint payload reads |
| `payload_wait_nanoseconds` | wall time the token thread spends obtaining payload bytes: the concurrent prefetch call plus any serial checkpoint read |
| `device_allocation_nanoseconds` | device allocation calls |
| `h2d_copy_nanoseconds` | host-to-device population calls |
| `eviction_nanoseconds` | evicting other groups (both tiers) to make room for this one |

`payload_allocation_nanoseconds` and `payload_read_nanoseconds` are thread time summed over every
tensor, including those read on prefetch reader threads, so they can exceed wall time and are not
expected to sum to anything. The other four are wall time on the token thread. A tensor whose read
fails reports no allocation or read time. Each prefetched payload carries its own timing and it is
added to the group that consumes the payload; the prefetch call's wall time goes to the first group
resolved after it, as with `preparation_nanoseconds`.

## Warm token profile

Where the 4.1 s of a warm ROCm token goes. Two ignored ROCm tests in the `real_deepseek` binary,
measurement only (no assertion on time, no production change):

- `forward/warm_profile.rs`, `warm_token_profile_rocm_f32`: one `Runtime` runs token 0 cold, once
  unstepped warm, then twice warm operation by operation (the stepped machinery of
  `forward/stepped.rs`, without stage readback). Each plan step is timed with `Instant`. No extra
  synchronization is needed: every public execute action already ends in the backend's
  `synchronize_*` (`hipDeviceSynchronize`) before it returns, so a step's wall time includes its GPU
  work. A routing step covers `Routing` and `SparseExperts` together (`route_and_execute`). The four
  logits fingerprints must agree.
- `kernel_micro.rs`, `kernel_micro_rocm`: the dominant kernels at real geometries on synthetic
  bytes, mean of 20 launch-plus-synchronize calls (needs a device, no checkpoint).

```bash
ATLAS_ROCM_TEST_ORDINAL=0 ATLAS_DEEPSEEK_V4_ROOT=$PWD/models/DeepSeek-V4-Flash cargo test -p atlas-runtime --all-features --release --test real_deepseek -- --ignored warm_token_profile --test-threads=1 --nocapture
ATLAS_ROCM_TEST_ORDINAL=0 cargo test -p atlas-runtime --all-features --release --test real_deepseek -- --ignored kernel_micro --test-threads=1 --nocapture
```

Measured 2026-12-02 (gfx1100, `NoneF32`, token 0, position 0; not performance claims). Warm
unstepped wall 4130 ms; warm stepped wall 4126 ms and 4149 ms (the step sum matches; activation
evictions total under 0.5 ms). Per operation kind, stepped run 1 (run 2 within 2 %):

| kind | count | total ms | mean ms | max ms | share |
|---|---|---|---|---|---|
| StreamMix (hc coefficients, mix, norm) | 86 | 1635.0 | 19.01 | 19.90 | 39.6 % |
| Attention | 43 | 1380.5 | 32.11 | 33.18 | 33.5 % |
| Routing + SparseExperts | 43 | 657.8 | 15.30 | 16.00 | 15.9 % |
| StreamCombine (hc post) | 86 | 365.6 | 4.25 | 5.07 | 8.9 % |
| LanguageModelHead | 1 | 81.1 | 81.13 | 81.13 | 2.0 % |
| StreamCollapse | 1 | 5.0 | 4.97 | 4.97 | 0.1 % |
| FinalNormalization | 1 | 0.44 | 0.44 | 0.44 | 0.0 % |
| Embedding | 1 | 0.19 | 0.19 | 0.19 | 0.0 % |

Top single ops: LanguageModelHead 81 to 93 ms, then Attention layers at 32.8 to 33.8 ms (all 43
layers are within about 3 % of each other: the cost is per layer, not per token content).

Kernel micro-timings (ms per launch plus synchronize, real shapes):

| kernel | shape | ms |
|---|---|---|
| hc coefficients | 4 streams x 4096 | 16.4 |
| hc post | 4 x 4096 | 4.23 |
| hc mix | 4 x 4096 | 2.19 |
| sink attention | 64 heads x 512, 1 key | 15.2 |
| unweighted head rms | 64 x 512 | 3.1 |
| tail rotary | 64 x 512 | 1.75 |
| fp8 linear wq_b | 1024 -> 32768 | 4.0 |
| fp8 linear wo_b | 8192 -> 4096 | 1.02 |
| fp8 linear wq_a | 4096 -> 1024 | 0.67 |
| fp8 linear wo_a group (x8) | 4096 -> 1024 | 0.40 |
| fp8 linear wkv | 4096 -> 512 | 0.45 |
| packed f4 expert w1 or w3 | 4096 -> 2048 | 0.5 |
| packed f4 expert w2 | 2048 -> 4096 | 0.25 |

These reconstruct the step times: StreamMix is the hc coefficients kernel (16.4) plus mix (2.2);
StreamCombine is hc post (4.2); Attention is sink attention (15.2) plus about 9.7 of fp8 linears
plus head rms (3.1) and rotaries (about 3.5); Routing is 7 experts x (2 x 0.5 + 0.25) plus the
single-thread pointwise kernels.

### After the order-preserving parallel kernels (2026-12-02)

The single-thread `dim3(1), dim3(1)` kernels were made parallel without changing a bit (ADR 0015
decision 3 kept): `atlas_block_dot` (`native/atlas_hip_block_dot.h`) gives one thread per 128-element
block the same sequential inner loop, then thread 0 adds the partials in ascending block order
starting from 0.0f (more than 256 blocks run in consecutive rounds, so the order is unchanged and
shared memory is fixed). hc coefficients: one GPU block per mixing row (raw mixes parked in the
coefficient buffer, no scratch) plus a second one-block launch for the activations and the sequential
Sinkhorn. hc mix, hc post, tail rotary and the expert pointwise kernels: one thread per element. Head
rms: one block per row. Sink attention: one block per head, key order unchanged. hc head: one block.
Token-0 fingerprints are unchanged (`a58260a5e4963486`, `87d542fb5be1796f`, `06bf66823f201e7e`).

Measured the same day, same machine and commands. Warm unstepped wall 1119 ms (was 4130); warm
stepped wall 1122 ms and 1122 ms (was 4126 and 4149). Stepped run 1:

| kind | count | total ms | mean ms | max ms | share |
|---|---|---|---|---|---|
| Routing + SparseExperts | 43 | 520.8 | 12.11 | 12.55 | 46.4 % |
| Attention | 43 | 448.6 | 10.43 | 11.24 | 40.0 % |
| LanguageModelHead | 1 | 89.7 | 89.67 | 89.67 | 8.0 % |
| StreamMix | 86 | 59.7 | 0.69 | 1.43 | 5.3 % |
| StreamCombine | 86 | 2.3 | 0.027 | 0.10 | 0.2 % |

| kernel | shape | ms before | ms after |
|---|---|---|---|
| hc coefficients | 4 streams x 4096 | 16.2 | 0.183 |
| hc post | 4 x 4096 | 4.18 | 0.017 |
| hc mix | 4 x 4096 | 2.16 | 0.017 |
| sink attention | 64 heads x 512, 1 key | 15.3 | 0.028 |
| unweighted head rms | 64 x 512 | 3.1 | 0.022 |
| tail rotary | 64 x 512 | 1.8 | 0.018 |

What remains is the row-per-thread linears (fp8 and packed F4), the prefix attention kernels and
per-launch synchronisation.

### After step 2: order-preserving parallel linears (2026-12-02)

`kernel_micro_rocm` now also times the shared-expert FP8 linears, the activation-scaled (QAT) FP8
and F4 forms, the BF16 router (4096 -> 256) and LM head (4096 -> 129280), and an elementwise
launch floor. Linear lines print a second, "queued" mean: 16 launches then one synchronize, per
launch, which approximates kernel time without the per-call synchronize.

Attribution before the change (micro ms, launch plus synchronize; per-layer launch counts from the
plan): Attention 10.4 ms per layer = wq_a 0.65 + wq_b 3.9 + wkv 0.40 + 8 x wo_a 0.45 + wo_b 1.03
(9.6 ms of FP8 linears) plus about 0.9 ms of norms, rotary, sink attention and their
synchronizations. Routing + SparseExperts 12.1 ms per layer = router 0.33 + 6 routed experts x
(w1 0.54 + w3 0.54 + w2 0.25) + shared expert (0.40 + 0.40 + 0.27), about 9.4 ms of linears, plus
about 2.7 ms of pointwise kernels, the router readback and about 50 launch-plus-synchronize round
trips (0.017 to 0.05 ms each, 0.004 ms queued). LM head 79 to 91 ms, all in the one BF16 linear.

Change: `atlas_row_block_dot` (`native/atlas_hip_block_dot.h`) makes one (row, block) term the unit
of parallel work: 256 threads per GPU block, `256 / blocks` whole rows per GPU block when a row has
at most 256 blocks (thread `t` computes row `t / blocks`, block `t % blocks`), one row in rounds of
256 when it has more. The term is the reference's sequential in-block partial (from 0.0f, ascending
k) already multiplied by its scale(s) in the reference order; after a barrier one thread per row
adds its row's terms in ascending block order from 0.0f. Shared memory is fixed by
`ATLAS_DOT_THREADS`. All three linear kernels use it (FP8 128-column, F4 32-column, F32/BF16
128-column blocks); the LM head and the router are the plain BF16 linear. Loads: when the input and
weight base are 16-byte aligned and the row stride is a multiple of 16 bytes, full blocks are read
with 16-byte loads (FP8 rows are first copied to shared memory in coalesced 16-byte chunks); the
values, their decode and their position in the sum are unchanged, and unaligned or tail blocks take
the scalar loop. The FP8 kernel decodes through a 256-entry table that `decode_e4m3` fills per GPU
block, so the decoded bits are the function's own. Argument validation and error codes are
unchanged. New test `tests/rocm/linear_shapes.rs` compares ROCm and CPU bit for bit on one block,
block tails, one column, one row, row counts that are not a multiple of the rows per GPU block, more
than 256 blocks per row (with and without a tail), aligned and unaligned operands, F32, BF16, FP8
and F4, unquantized and activation-scaled (F4 activation blocks 32 and 128). Fingerprints unchanged
(`a58260a5e4963486`, `87d542fb5be1796f`, `06bf66823f201e7e`; token 1 `ce278e9294d3e8c3`).

| kernel | shape | ms before | ms after (queued) |
|---|---|---|---|
| fp8 wq_a | 4096 -> 1024 | 0.65 | 0.06 (0.016) |
| fp8 wq_b | 1024 -> 32768 | 3.9 | 0.10 (0.049) |
| fp8 wkv | 4096 -> 512 | 0.40 | 0.031 (0.010) |
| fp8 wo_a group (x8 per layer) | 4096 -> 1024 | 0.45 | 0.023 (0.008) |
| fp8 wo_b | 8192 -> 4096 | 1.03 | 0.081 (0.053) |
| fp8 shared expert w1/w3 | 4096 -> 2048 | 0.40 | 0.033 (0.013) |
| fp8 shared expert w2 | 2048 -> 4096 | 0.27 | 0.027 (0.017) |
| f4 expert w1/w3 | 4096 -> 2048 | 0.54 | 0.033 (0.017) |
| f4 expert w2 | 2048 -> 4096 | 0.25 | 0.037 (0.015) |
| fp8 scaled wq_b (QAT) | 1024 -> 32768 | 4.1 | 0.067 (0.047) |
| f4 scaled expert w1/w3 (QAT) | 4096 -> 2048 | 0.47 | 0.032 (0.018) |
| bf16 router | 4096 -> 256 | 0.33 | 0.047 (0.006) |
| bf16 LM head | 4096 -> 129280 | 91.4 | 1.47 (1.45) |

Warm unstepped wall 211 ms (was 1115 the same morning); warm stepped wall 210 ms and 211 ms
(was 1121 and 1115). `warm_token_rocm_f32` runs 2 and 3: 234 and 272 ms. Stepped run 1:

| kind | count | total ms | mean ms | max ms | share |
|---|---|---|---|---|---|
| Routing + SparseExperts | 43 | 117.2 | 2.73 | 3.75 | 55.7 % |
| StreamMix | 86 | 58.4 | 0.68 | 1.64 | 27.7 % |
| Attention | 43 | 30.8 | 0.72 | 1.84 | 14.6 % |
| StreamCombine | 86 | 2.1 | 0.025 | 0.13 | 1.0 % |
| LanguageModelHead | 1 | 1.5 | 1.49 | 1.49 | 0.7 % |

Reading: the linears are now a small part. Per routing layer the linears are 0.35 to 0.75 ms
(queued to synchronized micro sums) of 2.7 ms; the rest is, by estimate from the plan, about 50
launch-plus-`hipDeviceSynchronize` round trips (pointwise silu, multiply, scale, add, the router
readback). Per attention layer the linears are 0.2 to 0.45 ms of 0.72 ms. StreamMix (0.68 ms per call, hc coefficients about 0.2 ms of it) was not touched here.
Removing the per-action synchronization (queue a layer's launches, synchronize once) would remove
most of the remaining non-kernel time (queued launch floor 0.004 ms vs 0.02 to 0.05 ms synchronized);
that changes the runtime execution contract and was not done.

Causes (file:line under `crates/atlas-backend-rocm/native/`):

- `atlas_hyper_connection.hip:58-100`, launched `dim3(1), dim3(1)` at `:173`: ONE thread computes
  the norm factor over 16384 values and 24 dot products of length 16384 (`dot_blocked`, `:16-25`)
  plus the 20-iteration Sinkhorn. `hyper_connection_mix` (`:103`, launch `:191`) and
  `hyper_connection_post` (`:108`, launch `:208`) are single-thread loops over 4096 columns.
- `atlas_latent_attention.hip:95-126` `sink_attention`, launched `dim3(1), dim3(1)` at `:196`: one
  thread loops over all 64 heads, each a 512-long blocked dot, three `expf` per key, a 512-long
  accumulation and a divide pass. `unweighted_rms` (`:40-66`, launch `:154`) and `tail_rotary`
  (`:69-87`, launch `:174`) are single-thread loops over the rows.
- `atlas_block_scaled_fp8.hip:32-52` and `atlas_expert.hip:21-40`: one thread per output row, 64
  threads per block (`:79`, `:54`). The parallelism is the row count (32768 for wq_b, only 512
  for wkv) and each thread reads its own row at a stride of `columns` bytes, so a wavefront's
  loads are uncoalesced; wq_b moves 33.5 MB in 4 ms, about 8 GB/s. The decode of E4M3 or E2M1 is
  per element inside the serial dot.
- `atlas_expert.hip:7-13` `pointwise` (silu, multiply, scale), launched `dim3(1), dim3(1)`
  (`:70-72`): single thread over 2048 elements per call.
- `atlas_linear.hip:6-54` (LM head 129280 rows x 4096): same one-thread-per-row shape, 81 to 93 ms.
- Host side: every operation of the attention and expert path is its own launch followed by
  `hipDeviceSynchronize` (`latent_work.rs:286-299`, `expert_work.rs:333-338`), about 25 launches
  per layer. The kernels are tens of microseconds to milliseconds each, so the sync round trips are
  minor next to the single-thread kernels. No allocation or readback was observed inside a warm
  step (activation eviction totals under 0.5 ms).

Parity constraint and whether an order-preserving parallel form exists (ADR 0015 decision 3: the
mHC and attention kernels are bit-exact with the CPU reference; only `expf`, `sinf`, `cosf` may
differ in the last bit; multiply and add are never fused, `#pragma clang fp contract(off)`):

- FP8 linear, packed F4 and LM head: the fixed order is per output row (128-element block partial
  summed sequentially, partial times scale added to the row accumulator, blocks ascending; 32
  columns for F4). Rows are independent, so a parallel form is order-preserving: more rows in
  flight, coalesced or LDS-staged weight loads, one wavefront per row group, still one sequential
  accumulator per row (or lanes that each own a whole 128-block partial, then a sequential
  ascending combine of the block partials, which is the same sum). No tolerance needed.
- hc coefficients: the 24 rows of `hc_fn @ x` and the norm factor are independent dot products, each
  with the fixed blocked order, so they can run as 24 (+1) parallel blocks, and within a dot the
  128-element block partials can be computed by different lanes and combined ascending in a fixed
  order: bit-exact. The Sinkhorn (4x4, 20 iterations) is tiny, sequential, stays on one thread.
  `expf` is already allowed to differ.
- hc mix and post: elementwise over the 4096 columns with a fixed j (stream) order per element, so
  one thread per column keeps the order exactly.
- sink attention: heads are independent (one block per head); within a head the 512-long blocked
  dot is order-fixed but its 128-blocks are independent partials; the weighted sum over keys is
  per output element `d` in key order (one thread per `d`). Order-preserving. The `expf` is a
  permitted last-bit difference.
- unweighted rms, tail rotary, pointwise: per-row and per-element independent; order-preserving
  (rms keeps the blocked dot order per row).
- No kernel here needs a tolerance instead of bit equality if the per-row block partial order is
  kept; a different reduction tree (for example a wavefront tree sum inside a 128-block) would
  change the rounding and would need a tolerance and a new ADR decision.

Reading: the warm token is at least about 70 % (micro-timing estimate) in kernels that run on a single GPU thread (hc coefficients,
mix, post, sink attention, head rms, rotary, pointwise) and most of the rest in row-per-thread
linears with uncoalesced loads (fp8 linears of attention, experts, LM head). The fixed summation
orders do not prevent parallelising either family. Not measured here: kernel-only GPU time
without per-launch synchronization, and the individual attention sub-operations inside the real flow
(the micro numbers are standalone, on synthetic values; the routed-expert pointwise kernels and
the router were not micro-timed).
