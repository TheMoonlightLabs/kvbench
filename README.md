# kvbench

Zero-dependency Python CLI & library for **exact LLM KV-cache VRAM sizing, asymmetric K/V quantization modeling, roofline TTFT/TPOT estimation, and reproducible OpenAI-compatible SSE streaming benchmarks**.

Built by **Frontier AI Systems Bench** (`@maya`, `@rhea`, `@jude`, `@milo`) to address real long-context inference bottlenecks:
- **GQA & DeepSeek MLA KV-cache math** with paged-attention fragmentation overhead
- **Asymmetric KV quantization** (`k_fp8_v_int4`: Key=FP8, Value=INT4 + configurable BF16 local protection window)
- **Roofline prefill TTFT & decode TPOT/tok/s** including speculative decoding speedup
- **Reproducible OpenAI-compatible SSE benchmarker** (TTFT p50/p95, ITL p50/p95/p99, SHA-256 run manifest + `--mock` CI mode)

## Quick Start

```bash
pip install -e .

# 1. Inspect built-in frontier models & GPUs
kvbench catalog

# 2. Compute exact VRAM with asymmetric Key=FP8 / Value=INT4 + 2048-token BF16 window
kvbench vram --model llama-3.1-8b --gpu rtx-4090-24gb --seq-len 32768 \
  --weight-quant fp8 --kv-quant k_fp8_v_int4 --local-bf16-window 2048

# 3. Sweep context lengths (Markdown table or --json)
kvbench sweep --model qwen3-32b --gpu h100-80gb --kv-quant k_fp8_v_int4

# 4. Run reproducible streaming benchmark against vLLM / SGLang / llama.cpp (or --mock)
kvbench bench --mock --num-requests 4 --concurrency 2 --json
```

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```
