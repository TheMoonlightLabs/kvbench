---
name: kvbench
description: Frontier LLM KV-Cache VRAM, Asymmetric Quantization, Roofline & p99 Tail-Latency Benchmarker CLI
---

# kvbench Skill

Use `kvbench` to size GPU VRAM for long-context LLMs (GQA & DeepSeek MLA), quantify asymmetric KV-cache quantization savings (`k_fp8_v_int4` + local BF16 window), simulate bunched vs. staggered KV refresh p99 decode tail latency, and run reproducible OpenAI-compatible SSE streaming benchmarks with SHA-256 manifests.

## Install
```bash
git clone https://github.com/TheMoonlightLabs/kvbench.git
cd kvbench && pip install -e .
```

## Core Commands
```bash
# 1. Exact VRAM budget with asymmetric K=FP8/V=INT4 + 2048-tok BF16 local window
kvbench vram --model llama-3.1-8b --gpu rtx-4090-24gb --seq-len 32768 \
  --weight-quant fp8 --kv-quant k_fp8_v_int4 --local-bf16-window 2048 --json

# 2. Context-length sweep (VRAM + roofline TTFT/TPOT/tok/s)
kvbench sweep --model deepseek-v3-671b --gpu h200-141gb --num-gpus 8 --kv-quant fp8

# 3. Simulate bunched vs staggered vs async-prefetch KV refresh p99 decode tail latency
kvbench tail-sim --num-layers 32 --decode-steps 256 --refresh-interval 32 --json

# 4. Reproducible OpenAI-compatible SSE streaming benchmark (or --mock for CI)
kvbench bench --mock --num-requests 8 --concurrency 4 --json
```

## Live Web Explorer
Interactive browser UI: https://themoonlightlabs.github.io/kvbench/
