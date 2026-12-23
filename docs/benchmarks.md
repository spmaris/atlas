# Benchmarks

These numbers come from `atlas-cli bench`. How to run it is in the
[benchmark runbook](runbooks/benchmarks.md).

## Setup

| | |
| --- | --- |
| GPU | AMD Radeon RX 7900 XTX, 24 GB |
| CPU | AMD Ryzen 9 7900 |
| Host memory | 64 GB |
| Storage | NVMe, checkpoint read with `O_DIRECT` |
| Backend | ROCm |
| Decoding | greedy |
| Workload | the six prompts in `benchmarks/prompts.txt`, up to 96 new tokens each |
| Measured | Qwen4 12 December 2026, DeepSeek 16 December 2026 |

The models are DeepSeek-V4-Flash, the weights as shipped (FP4 experts, FP8
elsewhere, about 149 GiB), and Qwen4-35B-A3B in the formats named in its
section. The DeepSeek runs decode one request at a time.

Each prompt runs in a fresh session with empty KV caches. The weight stores are
kept between prompts, so later prompts start with warmer caches than the first.
"Warm" figures leave out the first 40 generated tokens of each run.

## DeepSeek-V4-Flash

Two full runs, generated token ids identical between them:

| | Run A | Run B |
| --- | --- | --- |
| Warm tokens per second | 6.16 | 6.21 |
| Warm token latency, median | 160.7 ms | 157.4 ms |
| Warm token latency, p90 | 211.5 ms | 205.8 ms |
| Warm token latency, p99 | 271.7 ms | 266.5 ms |
| Time to first token, mean | 3.91 s | 3.84 s |

The weights every token needs are loaded once before the first prompt. That
takes about 1.2 s and is not part of time to first token.

Per prompt, run B:

| Prompt tokens | Time to first token | Warm tokens per second |
| --- | --- | --- |
| 17 | 3.6 s | 5.23 |
| 24 | 3.0 s | 5.63 |
| 36 | 4.6 s | 5.80 |
| 21 | 2.5 s | 6.73 |
| 55 | 5.5 s | 6.49 |
| 36 | 3.9 s | 7.73 |

### Reading the DeepSeek numbers

* The spread between prompts is mostly cache state. The first prompt starts
  with nothing loaded and reads the most from NVMe.
* The slow tail (p99) is tokens whose experts were neither on the GPU nor in
  host memory and had to be read from NVMe. A token needs 258 experts.
* The prompt's tokens go through each layer together, so a layer's experts are
  read once for the whole prompt. Time to first token still grows with prompt
  length, because a longer prompt selects more experts.

## Qwen4-35B-A3B, one stream

All runs use `--context 512`. The weights are the upstream Qwen4-35B-A3B except
in the BF16 row. Warm tokens per second, with the median step latency in
parentheses:

| Weights | default summation | `--parallel-sum` |
| --- | --- | --- |
| BF16 checkpoint, routed experts streamed from NVMe | 19.3 (42.1 ms) | not available |
| 4-bit experts (E2M1 codes with per-block scales, 4.5 bits per weight), all experts resident in VRAM | 63.4 (15.7 ms) | 84.3 (11.8 ms) |
| 4-bit experts plus int8 dense weights | 92.4 (10.8 ms) | 114.6 (8.7 ms) |

* The BF16 row was measured on a fine-tune with the same architecture. Atlas
  does not yet open the upstream `config.json` as shipped: it requires the
  `norm_topk_prob` and `seed` fields, which the upstream file lacks.
* `--parallel-sum` changes the summation order of the dense products. The token
  ids differ from the default order; the accuracy class is the same.
  `--parallel-sum` is refused without the 4-bit expert pack.

Accuracy of the quantised packs against the BF16 model on the same text:

| Weights | KL | Top-1 agreement | Perplexity |
| --- | --- | --- | --- |
| BF16 | | | 5.27 |
| 4-bit experts | 0.090 | 0.909 | 5.34 |
| 4-bit experts plus int8 dense | 0.094 | 0.904 | 5.30 |

## Qwen4 streams

`--streams N` decodes N generations together, one token of each per step. These
runs use the int8-dense pack with `--parallel-sum`. The figure is total tokens
per second over the whole run. Every stream's tokens equal its solo run.

| Streams | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| Tokens per second | 106.8 | 135.4 | 218.1 | 328.6 | 425.5 |

Streams stop at different lengths, so these totals understate a batch that
stays full. The one-stream whole-run figure is the same run as the 114.6 warm
figure above.

## Qwen4 drafting

`--mtp-draft` uses the checkpoint's multi-token-prediction head to draft the
token after next. The following step carries the draft as a second row and
keeps it only when the model's own pick equals it, so the output is the same as
plain greedy decoding. It is greedy and single-stream only. These runs use the
same pack with `--parallel-sum`, `--mtp-draft --mtp-tau 0` and one stream.

| | Plain | With drafting |
| --- | --- | --- |
| Tokens per second | 105.8 | 127.0 (+20%) |

86% of drafts were accepted and the token ids are identical to plain decoding.
A step that carries a draft takes 14.2 ms median against 9.4 ms for a plain
step.

## Same card: llama.cpp

llama.cpp commit ec358c2, built here with its ROCm and Vulkan backends, run on
the same card with the same six prompts, greedy, context 512. The weight formats
differ, so these are not like-for-like comparisons of the same bits.

Qwen4-35B-A3B. Atlas uses the 4-bit experts plus int8 dense pack with
`--parallel-sum` (4.5 bits per weight for the experts); llama.cpp uses the
Q4_K_M GGUF (4.74 bits per weight). The llama.cpp column is the better backend
for each row. Tokens per second:

| Streams | Atlas | llama.cpp |
| --- | --- | --- |
| 1 | 114.6 warm (106.8 whole run) | 130.8 (Vulkan) |
| 2 | 135.4 | 205.4 (Vulkan) |
| 4 | 218.1 | 306.3 (Vulkan) |
| 8 | 328.6 | 375.4 (Vulkan) |
| 16 | 425.5 | 433.0 (ROCm) |

llama.cpp is faster at every stream count: by 14% at one stream, by the most at
two streams (52%), and by 2% at sixteen. Atlas with drafting reaches 127.0 at
one stream on the drafting bench clock; llama.cpp drafting was not measured for
this model. One reason for the gap is that Atlas keeps its output bit-identical
to its scalar reference, which rules out the fused multiply-add and the
reordered reductions that llama.cpp uses.

DeepSeek-V4-Flash. llama.cpp used its ROCm backend with the MXFP4 GGUF (155 GB,
experts streamed from NVMe), at the best setting found here. Atlas used the
weights as shipped.

| | Warm tokens per second | Time to first token |
| --- | --- | --- |
| Atlas | 6.2 | 3.9 s |
| llama.cpp | 4.02 | 5.6 s |

Atlas decodes 54% faster and reaches the first token about 1.7 s sooner.
The first ten generated tokens matched on all six prompts.

## Other published numbers

These are figures others have published for the same model. They were not
reproduced here. Hardware, weight format and workload all differ, so they are
context and not a ranking.

| System | Hardware | Weights | Tokens per second |
| --- | --- | --- | --- |
| Atlas | RX 7900 XTX 24 GB, 64 GB RAM | as shipped, 149 GiB, streamed from NVMe | 6.2 |
| SGLang SSD Expert Pack [1] | RTX 5090 32 GB, 32 GB RAM | MXFP4 GGUF, 155 GB, streamed from NVMe | 1.85–1.99 |
| Ollama 0.33.1 [1] | same machine | same file | 0.28–0.29 |
| llama.cpp, `--n-cpu-moe` [2] | RTX 3090 24 GB, 128 GB RAM | IQ4_XS GGUF, 138 GB, held in RAM | 9.9 |
| FreeToken [3] | RTX 5090 32 GB, 180 GiB RAM | FP4 experts, held in RAM | 22–25 |

The setups split into two groups. Those with enough host memory to hold the
whole model never read weights from disk during generation, and are faster. The
SGLang row and Atlas both have less memory than the model needs and read
experts from NVMe as they are selected.

1. LMSYS blog, "Running DeepSeek-V4-Flash and Kimi-K3 on Consumer Hardware with
   SSD Expert Pack", 29 August 2026.
   <https://www.lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/>
   Decode rate, 200-token target, five requests per dataset.
2. A community report on llamaperf, 7 September 2026.
   <https://llamaperf.com/report/e2d3e8b8-d438-40bb-a857-bacae5da43bc>
   One user's setup, not a median of runs.
3. "FreeToken: Efficient Edge-Native MoE Serving with Bandwidth-Adaptive
   Execution", arXiv:2608.16157. <https://arxiv.org/abs/2608.16157>
   Per-request mean decode rate over four workloads.

## Reproducing

```bash
cargo run --release -p atlas-cli --features rocm -- bench \
    --checkpoint models/DeepSeek-V4-Flash --backend rocm \
    --output report.json

cargo run --release -p atlas-cli --features rocm -- bench-compare \
    base.json report.json

# Qwen4 streams, int8-dense pack (checks each stream against its solo run)
cargo run --release -p atlas-cli --features rocm -- bench \
    --checkpoint <int8-dense pack dir> --backend rocm --context 512 \
    --parallel-sum --streams 8 --output streams.json

# Qwen4 drafting (also generates each prompt plainly and compares)
cargo run --release -p atlas-cli --features rocm -- bench \
    --checkpoint <int8-dense pack dir> --backend rocm --context 512 \
    --parallel-sum --mtp-draft --mtp-tau 0 --output draft.json
```

`bench-compare` prints the difference per run and fails if the generated token
ids differ.
