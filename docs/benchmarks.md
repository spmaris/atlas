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
| Model | DeepSeek-V4-Flash, the weights as shipped (FP4 experts, FP8 elsewhere), about 149 GiB |
| Backend | ROCm |
| Decoding | greedy |
| Workload | the six prompts in `benchmarks/prompts.txt`, up to 96 new tokens each, one request at a time |

Each prompt runs in a fresh session with empty KV caches. The weight stores are
kept between prompts, so later prompts start with warmer caches than the first.
"Warm" figures leave out the first 40 generated tokens of each run.

## Results

Two full runs, generated token ids identical between them:

| | Run A | Run B |
| --- | --- | --- |
| Warm tokens per second | 6.32 | 6.37 |
| Warm token latency, median | 155.7 ms | 154.9 ms |
| Warm token latency, p90 | 201.9 ms | 200.1 ms |
| Warm token latency, p99 | 258.5 ms | 253.0 ms |
| Time to first token, mean | 7.10 s | 7.12 s |

The weights every token needs are loaded once before the first prompt. That
takes about 1.3 s and is not part of time to first token.

Per prompt, run B:

| Prompt tokens | Time to first token | Warm tokens per second |
| --- | --- | --- |
| 17 | 6.5 s | 5.48 |
| 24 | 5.5 s | 5.81 |
| 36 | 8.3 s | 5.95 |
| 21 | 4.4 s | 6.86 |
| 55 | 10.4 s | 6.65 |
| 36 | 7.7 s | 7.81 |

### Reading the numbers

* The spread between prompts is mostly cache state. The first prompt starts
  with nothing loaded and reads the most from NVMe.
* The slow tail (p99) is tokens whose experts were neither on the GPU nor in
  host memory and had to be read from NVMe. A token needs 258 experts.
* Time to first token is the weak spot. The prompt is processed one token at a
  time, and the first tokens of a session load the most weights.

## Other published numbers

These are figures others have published for the same model. They were not
reproduced here. Hardware, weight format and workload all differ, so they are
context and not a ranking.

| System | Hardware | Weights | Tokens per second |
| --- | --- | --- | --- |
| Atlas | RX 7900 XTX 24 GB, 64 GB RAM | as shipped, 149 GiB, streamed from NVMe | 6.3–6.4 |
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
```

`bench-compare` prints the difference per run and fails if the generated token
ids differ.
