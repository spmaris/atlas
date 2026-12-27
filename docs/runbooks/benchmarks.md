# Benchmarks

`atlas-cli bench` times a fixed prompt set through the same generation path as
`atlas-cli chat` and writes a JSON report. `atlas-cli bench-compare` diffs two reports.

## Running

```bash
atlas-cli bench --checkpoint <dir> --backend cpu|rocm --output report.json \
  [--select N] [--numerics f32|qat] [--max-new-tokens 96] \
  [--prompts file.txt] [--repeats 1] [--warmup-tokens 40] \
  [--precise] [--parallel-sum] [--context ROWS] \
  [--streams N [--skip-alone-check]] [--pair-rows] \
  [--mtp-draft [--draft-policy fixed|adaptive] [--mtp-depth N] [--mtp-tau P] [--mtp-p-min P]]
```

- The runtime is built once; every prompt then runs as a fresh single-turn
  conversation (no system prompt, greedy selection). Each request creates and
  evicts its own KV caches, so runs share no position state.
- Prompts: one per non-empty line, lines starting with `#` are comments. Without
  `--prompts` the built-in set (`benchmarks/prompts.txt`) runs. An empty set is refused.
- `--repeats N` runs the whole set N times, sweep after sweep.
- `--warmup-tokens N`: the "warm" statistics skip the first N generated tokens of
  each run (cold expert loads dominate them).
- Logging defaults to `warn`, as for chat; `--log-level info` shows per-run lines.
- By default linear arithmetic is fast and not bit-exact: int8 grouped linears
  over 17 or more inputs of a prompt chunk round activations to int8 per 32
  columns, and a 4-bit pack runs in the parallel order. The shared expert's down
  product runs in F16 matrix instructions over the same 17 or more rows. Prompt
  chunks of 17 or more rows run the 4-bit routed experts in F16 matrix instructions, and
  smaller chunks run them exactly. Prompt chunks of 4 or more tokens run the
  gated DeltaNet recurrence in fused operations with a different summation
  order; calls of 1 to 3 tokens run it exactly, and so do calls that keep the
  state after each token to undo drafts, whatever their length. Decode steps
  always use the exact kernels. `--precise` keeps the exact kernels and the
  summation order asked for. The report records it in `meta.arithmetic` (`fast`
  or `precise`); `chat` and `serve` take the same flag. `bench --streams` reads
  each prompt by itself in the same chunks as its solo run, so its alone check
  holds under both. `serve` reads the prompts of waiting requests together, up to
  512 rows in one chunk (256 while a stream decodes), with one decode step
  between chunks. It keeps every row in the kind of chunk (1 to 16 rows, 17 to
  63, or more) it has when the prompt is read alone, and gives no prompt fewer
  than 4 rows of a shared chunk, so replies do not depend on load under either.
- `--parallel-sum` adds long reductions in a fixed parallel order instead of one
  left-to-right chain (4-bit pack only). It changes the logits, so compare only
  reports made with the same setting; the report records it in `meta.summation`.
- `--context ROWS` sizes the sequence state (default 4096, at most the model's
  `max_position_embeddings`). A run that does not fit is refused.
- `--streams N` (Qwen4) decodes N prompts together, one token of each per step.
  It uses the first N prompts of the set; past the set size the prompts repeat
  with " (variant K)" appended. By default each stream is then decoded alone
  and its tokens compared; `--skip-alone-check` skips that. The run fails when
  any stream differs from its solo run.
- `--pair-rows` (Qwen4) decodes each prompt twice: plainly, then with every step
  carrying two rows of the sequence, the second fed the token the plain run
  picked next. It reports both step latencies and fails when the tokens differ.
- `--mtp-draft` (Qwen4, greedy, one stream, needs the `mtp.*` tensors) drafts a
  token with the checkpoint's multi-token-prediction head and checks it in the
  next step. It also generates each prompt plainly and fails when any step
  differs. `--mtp-draft` conflicts with `--pair-rows` and cannot be combined
  with `--streams` above 1.
- `--draft-policy` chooses how many rows each walk drafts. `adaptive` picks the
  number per walk from the head's confidence and the run's earlier walks, up to
  `--mtp-depth` rows (1 to 3, default 3). `fixed` drafts up to `--mtp-depth`
  rows (default 1): the first when the head's top probability reaches
  `--mtp-tau P`, each further one when it reaches `--mtp-p-min P` (both default
  0, always). Without `--draft-policy` the policy is adaptive, or fixed when
  `--mtp-tau` or `--mtp-p-min` is given; either of the two with
  `--draft-policy adaptive` is an error. The output is the same under every
  choice. `chat` takes the same four options with `--mtp-draft`.
- `--streams` above 1, `--pair-rows` and `--mtp-draft` each write their own
  report, described under "Report fields", not the standard one.
- A table is printed and the report is written to `--output`. The first failing run
  ends the benchmark with its error and writes no report.

## Report fields

Top level: `schema` (currently 1), `meta`, `runs`, `summary`.

- `meta`: `atlas_version`, `backend`, `numerics`, `device_name`, `device_memory_bytes`,
  `max_new_tokens`, `repeats`, `warmup_tokens`, `prompt_source`.
- `runs[]`: `prompt_index`, `repeat`, `prompt`, `prompt_tokens`, `generated_tokens`,
  `stop_reason`, `prefill_ms` (prompt forwards whose logits are discarded),
  `time_to_first_token_ms` (prefill plus the first step), `token_latency_ms` and
  `warm_token_latency_ms` (`mean`, `p50`, `p90`, `p99`, `max`; nearest-rank percentiles),
  `tokens_per_second`, `warm_tokens_per_second`, `token_digest`, `logits_digest`, `text`, `token_ids`,
  `token_latencies_ms`, `routing_per_token`.
- `routing_per_token`: mean per generated token of `storage_hits`, `ram_hits`, `vram_hits`,
  `device_evictions`, `host_evictions`, `checkpoint_bytes`, `h2d_bytes` and the stage
  timers in ms (`preparation`, `payload_read`, `payload_wait`, `h2d_copy`, `eviction`,
  `execution`, `synchronization`, `barrier`, `logits_readback`). Prefill tokens are not
  included, only generated ones.
- `summary`: `runs`, token totals, `mean_time_to_first_token_ms`, pooled
  `warm_token_latency_ms`, `tokens_per_second`, `warm_tokens_per_second`, `digest`,
  `logits_digest`.
- `token_digest` is FNV-1a 64 over the generated token ids (each as little-endian u64),
  hex. `summary.digest` chains the run digests and is printed as `token_digest=`. Equal
  values show equal tokens, not equal logits.
- `logits_digest` is FNV-1a 64 over the digests of all logits of every step, hex, and
  `summary.logits_digest` chains the runs. It is null, and not printed, unless every step
  has a digest (`--no-logits-digest` turns them off). The streams, pair-rows and drafting
  reports print `token_digest=` only.

### Streams report (`--streams N`, N above 1)

Top level: `streams`, `summation`, `arithmetic`, `kv_cache_bytes`, `prefill_ms`, `decode_ms`,
`generated_tokens`, `tokens_per_second` (generated tokens over `decode_ms`, the
batched decode only), `full_steps` (steps after the warmup that ran every
stream), `full_step_ms` (latency statistics of those steps),
`per_stream_tokens_per_second` (1000 over the median full step in ms),
`alone_step_ms` (the first stream decoded alone, same tokens),
`marginal_ms_per_extra_stream` (median full step minus median alone step, over
N - 1), `alone_equal`, `peak_device_used_bytes`, `digest` and `runs[]`. The
`alone_*`, `marginal_*` and `alone_equal` fields are null with
`--skip-alone-check`. Each `runs[]` entry has `prompt_tokens`, `token_ids`,
`token_digest`, `alone_equal` and `first_divergence`.

### Pair-rows report (`--pair-rows`)

`prompts[]`: `prompt_tokens`, `generated_tokens`, `plain_digest`,
`paired_digest`, `equal`, `first_divergence`. `totals`: `plain_step_ms`,
`pair_step_ms`, `pair_extra_ms`, `plain_tokens_per_second`,
`paired_tokens_per_second`, `pair_steps` and `plain_steps` (steps after the
warmup), `all_equal`, `digest`.

### Drafting report (`--mtp-draft`)

`prompts[]`: `prompt_tokens`, `generated_tokens`, `digest`, `equal`,
`first_difference`, `drafted`, `accepted`, `rollbacks`, `trunk_walks`.
`totals`: `policy` (`fixed` or `adaptive`), `tau`, `p_min` (both 0 under
`adaptive`), `depth` (the most rows per walk), `plain_step_ms`, `draft_step_ms`, `plain_tokens_per_second`,
`draft_tokens_per_second`, `draft_rate` (trunk walks that carried a draft over
all trunk walks), `acceptance` (accepted over drafted), `tokens_per_walk`,
`head_ms`, `drafted`, `accepted`, `rollbacks`, `trunk_walks`, `all_equal`,
`digest`.

In all three, the latency statistics are `mean`, `p50`, `p90`, `p99` and `max`,
and the warmup is `--warmup-tokens`.

## Comparing two builds

```bash
atlas-cli bench --checkpoint <dir> --backend rocm --output base.json   # old build
atlas-cli bench --checkpoint <dir> --backend rocm --output new.json    # new build, same flags
atlas-cli bench-compare base.json new.json
```

Use the same checkpoint, backend, numerics, prompt set and options for both runs.
`bench-compare` prints, per run and for the summary, base -> new with absolute and
percentage deltas of time to first token, warm p50/p90/p99 and warm tokens per second.
It ends with `SAME_TOKENS`, or with `DIFFERENT_TOKENS: runs [...]` and a non-zero exit when
the generated tokens differ (a numerics change, not a speed change). Reports with
different schema versions or run counts are refused.
