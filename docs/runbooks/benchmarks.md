# Benchmarks

`atlas-cli bench` times a fixed prompt set through the same generation path as
`atlas-cli chat` and writes a JSON report. `atlas-cli bench-compare` diffs two reports.

## Running

```bash
atlas-cli bench --checkpoint <dir> --backend cpu|rocm --output report.json \
  [--select N] [--numerics f32|qat] [--max-new-tokens 96] \
  [--prompts file.txt] [--repeats 1] [--warmup-tokens 40]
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
  `tokens_per_second`, `warm_tokens_per_second`, `token_digest`, `text`, `token_ids`,
  `token_latencies_ms`, `routing_per_token`.
- `routing_per_token`: mean per generated token of `storage_hits`, `ram_hits`, `vram_hits`,
  `device_evictions`, `host_evictions`, `checkpoint_bytes`, `h2d_bytes` and the stage
  timers in ms (`preparation`, `payload_read`, `payload_wait`, `h2d_copy`, `eviction`,
  `execution`, `synchronization`, `barrier`, `logits_readback`). Prefill tokens are not
  included, only generated ones.
- `summary`: `runs`, token totals, `mean_time_to_first_token_ms`, pooled
  `warm_token_latency_ms`, `tokens_per_second`, `warm_tokens_per_second`, `digest`.
- `token_digest` is FNV-1a 64 over the generated token ids (each as little-endian u64),
  hex. `summary.digest` chains the run digests.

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
