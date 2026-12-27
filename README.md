# Atlas

Atlas is a pure-Rust inference engine for DeepSeek-V4-Flash and Qwen4-35B-A3B.
It has a ROCm/HIP backend for AMD GPUs and a scalar CPU reference backend. An
independent scalar oracle that shares no code with the engine is used to check
both.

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

`--checkpoint` also takes a DeepSeek V4 or V4.1 GGUF file (the first part, if
it is split) with `tokenizer.json` beside it, so Atlas and llama.cpp can share
one file. `--ple` names the n-gram table of V4.1 if it is a separate file. See [checkpoint formats](docs/architecture.md#checkpoint-formats).

The checkpoint is about 149 GiB and the routed expert weights do not fit in
device memory, so Atlas keeps them in three tiers (device memory, host memory
and the checkpoint on disk), evicts the least recently used and reloads them as
needed.

Measured with `atlas-cli bench` (six prompts, up to 96 new tokens each, greedy)
on a Radeon RX 7900 XTX (24 GB) with 64 GB of host memory and the checkpoint on
NVMe:

| | |
| --- | --- |
| Steady-state generation | about 6.2 tokens per second (5.2 to 7.7 by prompt) |
| Per-token latency after warm-up | about 159 ms median, 209 ms 90th percentile |
| Time to first token | 2.5 to 5.5 seconds for prompts of 17 to 55 tokens |

Known limits: the figures above are for DeepSeek-V4-Flash; ROCm is the only GPU
backend; a run holds about 54 GiB of host memory; the upstream Qwen4-35B-A3B
`config.json` is not opened as shipped (it needs the `norm_topk_prob` and `seed`
fields added, which the upstream file lacks); token drafting is greedy and
single-stream only.

### Qwen4-35B-A3B

`atlas-cli` selects the model family from `config.json`. Qwen4 runs on both
backends. With `--precise` its logits are bit-equal to the oracle; the default
fast mode rounds differently in some kernels. Same card, `--context 512`, one
stream, warm tokens per second (median step latency), measured on 12 December
2026, before the fast mode:

| Weights | default summation | `--parallel-sum` |
| --- | --- | --- |
| BF16 checkpoint, routed experts streamed from NVMe | 19.3 (42.1 ms) | not available |
| 4-bit experts (E2M1 codes with per-block scales, 4.5 bits per weight), all resident in VRAM | 63.4 (15.7 ms) | 84.3 (11.8 ms) |
| 4-bit experts plus int8 dense weights | 92.4 (10.8 ms) | 114.6 (8.7 ms) |

`--parallel-sum` changes the summation order of the dense products, so the
token ids differ, with the same accuracy class. `docs/benchmarks.md` has the
accuracy figures and the details of the BF16 row.

* `--streams N` (on `bench` and `serve`) decodes N generations together, one
  token of each per step. Each stream's tokens equal what it produces alone.
  With the int8-dense pack and `--parallel-sum`, `serve` gives 502 tokens per
  second in total for 16 requests against 134 for one, prompt reading included
  (25 December 2026).
* `--mtp-draft` (on `chat` and `bench`) drafts the tokens after next with the
  checkpoint's multi-token-prediction head and keeps a draft only when the
  model's own pick equals it, so the output is identical to plain greedy
  decoding. By default the policy is adaptive: each step drafts up to 3 tokens,
  as many as the head's confidence and the run so far justify
  (`--mtp-depth` lowers the limit). `--draft-policy fixed`, or giving
  `--mtp-tau <p>` or `--mtp-p-min <p>`, uses fixed thresholds instead, at one
  drafted token per step unless `--mtp-depth` says more. Measured with the
  fixed policy at depth 1, on the same pack it takes one stream from 105.8 to
  127.0 tokens per second (+20%), with 86% of drafts accepted. It needs a
  checkpoint or pack that contains the `mtp.*` tensors.

On the same card and the same text, compared with llama.cpp and a Q4_K_M GGUF
(25 December 2026): Atlas gives 24% more tokens per second at 16 simultaneous
requests, 13% more at 8, and about the same at 1 to 4 and at 32. Its first token
comes sooner for prompts of 540 to 3,412 tokens. llama.cpp generates 2 to 5%
faster for a single user. On DeepSeek-V4-Flash Atlas was faster when last
measured. The weight formats differ and answer quality was not compared; see the
"Same card: llama.cpp" section of `docs/benchmarks.md`.

`--context <rows>` (default 4,096) sizes the Qwen4 context; past 2,048 rows the
attention indexer limits each query to the best-scoring key groups, and about
20,000 rows fit beside the resident pack.

### Serving

`atlas-cli serve` exposes a loaded checkpoint over an OpenAI-style HTTP chat
API:

```bash
cargo run --release -p atlas-cli --features rocm -- serve \
    --checkpoint <dir> --backend rocm --streams 4
```

The routes are `GET /health`, `GET /v1/models` and `POST /v1/chat/completions`.
The chat route returns either one JSON reply or, with `"stream": true`,
server-sent events. It accepts `max_tokens`, `stop`, `temperature`, `top_p`
and `seed` (greedy unless a temperature above 0 or a `top_p` asks for
sampling); log probabilities, `n` above 1 and penalties are refused. A
`max_tokens` above what the context has left is cut to it; a prompt that does
not fit gets `context_length_exceeded`.

For Qwen4 the chat route also takes OpenAI-style function tools: `tools`,
assistant `tool_calls`, `tool` results and text content parts. Calls come back
as `tool_calls` with `finish_reason` `tool_calls`. Nothing constrains the
decoding, so `tool_choice` is `auto` (the default) or `none`. A reply that ends
inside a call keeps that text in `content`, and `stop` strings apply to the text
before it is read for calls. DeepSeek checkpoints refuse tools.

Qwen4 thinking is off unless a request asks for it. `reasoning_effort` takes
`none` or `off` (off), `minimal` or `low` (low), `medium` or `high` (high) and
`xhigh` or `max` (xhigh); any other value is refused.
`chat_template_kwargs.enable_thinking` set to `true` without an effort means
high, `false` means off, and a value that contradicts the effort is refused.
With thinking on, the reply's reasoning comes as `reasoning_content`, ahead of
`content`; `stop` strings and tool calls are read from `content` only. Thinking
counts toward `max_tokens`, so a reply cut while thinking has empty `content`
and `finish_reason` `length`. Send `reasoning_content` back with the assistant
turn to keep it in the history. The first line of the prompt names the level, so
changing it within a conversation reads that conversation in full again.
DeepSeek checkpoints ignore both fields.

`--streams` (1 to 64, more than 1 for Qwen4 only) sets how many requests decode
together, `--queue` (default 32) how many may wait behind them before further
ones get HTTP 429, and `--default-max-tokens` (default 1024) the reply length
when a request names none. With one stream the server keeps the conversation of
the previous request and reads only what a follow-up adds. `--park-ram <GiB>`
(Qwen4, one stream, off by default) also keeps earlier conversations in host
memory, so that several clients can take turns; at the limit conversations
under 4,096 tokens are dropped first, then the least recently used, and a
dropped one is read in full at its next request. `--host` defaults to 127.0.0.1 and `--port` to 8080.
The server has no authentication: any `--host` other than loopback makes the
model reachable by everyone who can reach that address.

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
| `atlas-checkpoint` | Checkpoint index and payload reading, safetensors and GGUF |
| `atlas-models` | Facade re-exporting the model crates under `crates/models/` |
| `atlas-model-api` | Model adapter trait, tensor resolution and the shared error type |
| `atlas-model-deepseek-v4` | DeepSeek V4 Flash adapter |
| `atlas-model-deepseek-v41` | DeepSeek V4.1 Flash adapter; builds the text plan |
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
`--streams`, `--pair-rows` and `--mtp-draft` select the Qwen4 modes. See
`docs/runbooks/benchmarks.md`.

## Documentation

* `docs/architecture.md`: how Atlas works, with diagrams.
* `docs/benchmarks.md`: measured speed and how it compares.
* `docs/README.md`: index of runbooks.
* `docs/runbooks/real-deepseek-single-token-runbook.md`: running the real-model
  tests and the release gate.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
