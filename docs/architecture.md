# Atlas architecture

Atlas runs DeepSeek-V4-Flash, a mixture-of-experts model whose checkpoint is
about 149 GiB, on a single 24 GB GPU. The checkpoint does not fit in GPU memory
or in host memory, so Atlas keeps the weights in three tiers and moves expert
weights between them while it generates.

This page describes the design as built.

## The problem

Each of the 43 layers has 256 routed experts, and a token uses 6 of them per
layer. One expert is a group of six tensors, about 12.75 MiB as stored. There
are 11,008 such groups, about 137 GiB in total. A token needs 258 of them
(6 × 43), which is about 3.2 GiB. Which 258 is decided by the router, one layer
at a time, while the token is being computed.

Everything else (attention, routers, shared experts and the head) is needed by
every token and stays on the GPU. The embedding table does not: a token needs
one row of it, which is read from the checkpoint.

| Quantity | Value |
| --- | --- |
| Layers | 43 |
| Hidden size | 4096 |
| Vocabulary | 129,280 |
| Routed experts per layer | 256 |
| Experts used per token per layer | 6 |
| Shared experts per layer | 1 |
| Expert weight format | FP4 (E2M1), two values per byte, with UE8M0 block scales |
| Other weight format | FP8 (E4M3), 128 × 128 block scales |
| Stored size of one routed expert | 13,369,344 bytes |

Atlas executes the weights as DeepSeek ships them. It does not convert or
re-quantise the checkpoint.

## Three weight tiers

![Three weight tiers](diagrams/weight-tiers.png)

A weight group is in one of three places:

* **GPU memory.** The group can be used at once.
* **Host memory.** The group has been read and needs one host-to-device copy.
* **NVMe.** The group must be read from the checkpoint first.

Atlas tracks the host and device state of every group separately.
Each tier state is one of `Absent`, `Loading`, `Resident`, `Evicting` or
`Failed`.

Weight groups come in two kinds:

* **Required groups** are needed by every token. They are loaded once and are
  never evicted.
* **Routed groups** are the experts. A layer lists its 256 candidates, and the
  router's decision names the 6 to prepare.

### When a selected expert is not on the GPU

1. The router scores are read back to the host and the 6 experts are chosen.
2. The 6 groups, and the layer's required groups, are protected from eviction
   for the duration of the layer.
3. Groups that are on NVMe are read by a small pool of reader threads. Reads use
   `O_DIRECT` into page-aligned buffers taken from a bounded pool, so the page
   cache is bypassed and no buffer is allocated per read. If the filesystem
   refuses direct I/O, the same bytes are read through the buffered descriptor.
4. The group is committed to the host store, then copied to a device
   allocation and committed to the device store.
5. If a store is full, the routed groups used least often in the recent past
   are evicted until the new group fits. Victims are chosen before anything is
   evicted. If the victims cannot cover the shortfall, nothing is evicted and
   the original error is returned.
6. The device allocations of an evicted group are kept as spares and reused by
   the next upload of the same size, instead of being freed and allocated again.

A group evicted from the host is read again from the checkpoint the next time
it is selected. A group evicted from the GPU usually still has its host copy.

### When a read fails

A group whose read from the checkpoint fails ends the request with an error that
names the file and the tensor, and its host tier becomes `Failed`. The next
request gives it one new attempt at its start. Nothing is tried again inside a
request. If the file is still broken, that request reports the failed read too.

A failed eviction from the host and every failure of the GPU tier are not
retried. Memory may still be owned there, or the state of the device is
uncertain, so the group stays failed until Atlas is restarted. Parallel streams
(`atlas-cli serve --streams` above one) do not make the new attempt either.

### Memory budget

`atlas-cli` sizes the stores from free memory at start-up. On a discrete GPU the
device store gets free device memory less the KV cache, an activation budget
(256 MiB) and a margin (1 GiB). The host store gets available host memory less
a 4 GiB margin. On a device that shares host memory, the host store is only a
staging area and the device store gets the rest.

A model whose experts move between disk, host and GPU gets two more deductions.
Experts read ahead of their use lie beside the host store: at most 1 GiB of them
are queued, being read or unclaimed at a time, the others wait in the order the
walk needs them. An expert that is needed while it still waits is read at once
by the thread that needs it. Buffers of evicted experts are kept for the next
reads, up to a fixed 1 GiB of their own; what does not fit is freed. The cap is
that large because the buffers of evicted experts come back while no new read
takes them once a layer's reads end; kept, they serve the next layer.

The host store leaves 1 GiB plus 224 MiB for both, beside the 4 GiB margin. The
two bounds are 1 GiB each, but the buffers trade places: a read takes a kept one
and an evicted expert gives one back. Measured with DeepSeek V4.1 Flash and a
48 GiB store over 12 prompts of 96 tokens: no buffer dropped, and everything
beside the store flat at 1.52 GB, so about 4 GB of the 5.6 GB reserve stay free.
If both were full they would take 2 GiB, 0.78 GiB of it out of the 4 GiB margin.
DeepSeek V4 gets the same reserve; what the smaller store costs it is not
measured.

The device store counts each expert with what the driver hands out for its
tensors, as reported by the backend (`allocation_footprint`), not with what they
contain. Models whose packed experts all stay on the GPU keep the budget above.
Nothing is reserved for their kept read buffers, so those are capped at 224 MiB,
out of the 4 GiB margin.

## The life of a token

![Token flow](diagrams/token-flow.png)

A model adapter turns the checkpoint configuration into a `ModelPlan`: an
ordered list of operations with the weight groups each one needs. The runtime
walks the plan in order. One layer is seven operations:

1. mix the residual streams (hyper-connection)
2. attention
3. combine the streams
4. mix the residual streams
5. routing: score the experts and select 6
6. the selected experts and the shared expert
7. combine the streams

After the last layer come the stream collapse, the final normalisation and the
language-model head. The logits are read back to the host, where the next token
is chosen by greedy argmax or by seeded temperature, top-k and top-p sampling.

All tensor arithmetic runs on the device. The host reads back two things per
token: the router scores of each layer and the final logits. Prompt tokens
other than the last skip the head and the logits.

### Attention

DeepSeek-V4-Flash uses three kinds of attention, chosen per layer by its
compression ratio:

| Ratio | Layers | What the layer attends to |
| --- | --- | --- |
| 0 | 2 | a sliding window of the last 128 positions |
| 128 | 20 | the window and a compressed summary of older positions |
| 4 | 21 | the window and compressed rows chosen by an indexer (top 512) |

Each kind has its own KV cache. Caches belong to
one generation request and are released when it ends.

### Checkpoint formats

The rest of Atlas sees one `CheckpointIndex`, whichever format is on disk.

* **Safetensors:** the published checkpoint of any supported family.
* **GGUF:** DeepSeek V4 and V4.1 files as llama.cpp's converter writes them, in
  one file or split. `atlas-checkpoint` parses the format; the model adapter maps GGUF
  tensor names to the published ones and reads the settings from the metadata.
  Settings that are missing come from a `config.json` beside the file, and
  Atlas reports which. `tokenizer.json` must lie beside the file, because GGUF
  only names the pre-tokenizer rule and does not contain it.

DeepSeek V4.1 files differ from the published checkpoint in two places:

* The Engram tables of all layers are joined, in layer order, in one matrix,
  `per_layer_token_embd`. The scales lie inside its rows, so a row is one disk
  read instead of two. The reader thread decodes a row to F32.
* `engram_gate` holds the product of the published query and key weights in F32.
  The product of two BF16 values is exact in F32, so nothing is lost.

The table may also come in a file of its own: `--ple <file>` names it, and the
part that it replaces may then be absent. A table file renamed to that missing
part works without the option. The file lists the class of every token and the
constants of the row hash. Atlas derives both itself and refuses a file that
disagrees, because a wrong hash would only show as bad text.

Nothing is rounded again when a GGUF file is read:

| GGUF type | Used for | What Atlas does |
| --- | --- | --- |
| MXFP4 | routed experts | splits the blocks into the FP4 codes and scales of the published checkpoint |
| Q8_0 | matrices, embedding, head | keeps codes and scales, grouped per row; the kernels multiply `code * scale` |
| Q8_0, Q5_K, BF16, F32 | Engram table | decodes each row to F32, exactly, when read |
| Q8_0 | hyper-connection matrices, compressor position tables | decodes to F32, exactly, when read; they are small and the kernels take only F32 |
| BF16, F32 | matrices, norms, router | as stored |
| I32 | hash routing table | widens to I64 |

Other types, such as Q4_K, are recognised but refused by the plan.

A GGUF file stacks the experts of a layer, so one expert lies in three ranges
(gate, up, down). Atlas reads exactly those ranges, together, and keeps the
expert as one residency unit. The MXFP4 split runs on the CPU in the reader
thread, once per disk read. RAM and VRAM copies and the expert kernels are
therefore the same as with safetensors.

Results against the safetensors checkpoint:

* A GGUF file with **BF16** matrices gives identical logits: every published FP8
  value fits BF16.
* A GGUF file with **Q8_0** matrices does not. Q8_0 is a different rounding of
  those weights, so logits differ and generated text can differ. The same holds
  for an Engram table in Q8_0 or Q5_K.

### Synchronisation

A token launches a few thousand GPU kernels. Waiting for the device after each
one is safe but slow. The runtime can instead defer the wait to the end of a
stage or of the token. Activations retired while launches are still in flight
are held, and still counted against capacity, until one wait confirms the
launches have finished. A host readback, and any upload of new weights, forces
that wait first.

## Crates

| Crate | Role | Depends on |
| --- | --- | --- |
| `atlas-core` | Model plans, identifiers and execution contracts | none |
| `atlas-checkpoint` | Checkpoint index and payload reading, safetensors and GGUF | core |
| `atlas-models` | Facade re-exporting the model crates under `crates/models/` | model crates |
| `atlas-model-api` | Adapter trait, tensor resolution, shared error type | core, checkpoint |
| `atlas-model-deepseek-v4` | DeepSeek V4 Flash adapter; builds the plan | core, checkpoint, model-api |
| `atlas-model-deepseek-v41` | DeepSeek V4.1 Flash adapter; builds the text plan | core, checkpoint, model-api |
| `atlas-model-qwen4` | Qwen4 config, tensor inventory, weight groups | core, checkpoint, model-api |
| `atlas-model-synthetic` | Synthetic MoE adapter for tests | core, checkpoint, model-api |
| `atlas-backend` | Backend-neutral traits and types | core |
| `atlas-backend-cpu` | Scalar reference backend | core, backend |
| `atlas-backend-rocm` | ROCm/HIP backend and its native kernels | core, backend |
| `atlas-runtime` | Scheduling, weight stores, eviction and forward execution | core, checkpoint, backend |
| `atlas-tokenizer` | Tokenizer | none |
| `atlas-cli` | Command-line front end | all of the above |
| `atlas-oracle` | Independent reference implementation | none |
| `atlas-testkit` | Test fixtures (dev-dependency only) | |

The runtime does not depend on a concrete backend or on a model family. It is
generic over the backend traits and executes whatever plan the adapter built.

## Backends

A backend implements a set of small traits in `atlas-backend`, one per
operation: embedding, linear, block-scaled FP8 linear, packed FP4, RMS
normalisation, rotary embedding, the attention variants, compressor pooling,
indexer scoring, hyper-connections, the expert activation kernels, and bounded
readback of scores and logits.

* **`atlas-backend-cpu`** is a scalar reference. It favours clarity over speed.
* **`atlas-backend-rocm`** runs on AMD GPUs through HIP. Its kernels are in
  `crates/backends/rocm/native/` and are compiled with `hipcc` when the
  `rocm` feature is on. Floating-point contraction is disabled
  (`-ffp-contract=off`) so that results match the reference.

`unsafe` is confined to `atlas-backend-rocm`.

## Correctness

`atlas-oracle` is a separate scalar implementation of the model, translated
from DeepSeek's reference code. It shares no code with the engine and depends
on no Atlas crate.

Atlas has two numerics policies. `F32` computes in single precision with no
activation quantisation. `UpstreamQat` follows the upstream reference: FP8
activation quantisation before quantised matrix products and BF16 rounding at
the same points. Under `UpstreamQat`, single-position execution on real weights
is bit-identical to the oracle on both backends. Generation is checked against
the oracle over short sequences.

Performance work is held to the same rule: a change must not alter the order or
grouping of any floating-point reduction, and the generated token ids must be
unchanged. `atlas-cli bench-compare` checks this between two runs.

## Observability

Every token emits a `token routing summary` tracing event with:

* how many selected experts were found on the GPU, in host memory or on NVMe
* bytes read from the checkpoint and bytes copied to the device
* device and host evictions
* time spent reading, allocating, copying, evicting, executing and waiting

`atlas-cli bench` turns these into a JSON report. See
[benchmarks](benchmarks.md).

## Limits

* Two model families: DeepSeek-V4-Flash, which this document describes, and
  Qwen4-35B-A3B.
* One GPU backend: ROCm. There is no CUDA or Metal backend.
* DeepSeek-V4-Flash reads the experts its prompt selects from NVMe, so time to
  first token grows with prompt length.
* DeepSeek-V4-Flash runs one request at a time. Qwen4 decodes several streams
  per step, and `atlas-cli serve` exposes an HTTP chat API with no
  authentication.
