#!/usr/bin/env python3
"""Deterministically generate the Frontier LLM KV-Cache & Context-Trap Benchmark Dataset."""

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kvbench.models import MODELS, GPUS
from kvbench.calculator import KVQuantMode, compute_vram, compute_roofline
from kvbench.tail_latency import simulate_kv_refresh_tail
from kvbench.context_audit import simulate_compaction_cost


def build_dataset() -> dict:
    vram_matrix = []
    for m_key, m_spec in MODELS.items():
        gpu_key = "h200-141gb" if m_spec.params_b >= 100 else "h100-80gb"
        num_gpus = 8 if m_spec.params_b >= 600 else (2 if m_spec.params_b >= 100 else 1)
        gpu_spec = GPUS[gpu_key]
        for ctx in (8192, 32768, 131072):
            for kvq in (KVQuantMode.BF16, KVQuantMode.FP8, KVQuantMode.K_FP8_V_INT4, KVQuantMode.INT4):
                v = compute_vram(
                    m_spec, gpu_spec, seq_len=ctx, batch_size=1, weight_quant="fp8",
                    kv_quant=kvq, num_gpus=num_gpus,
                    local_bf16_window=2048 if kvq == KVQuantMode.K_FP8_V_INT4 else 0,
                )
                r = compute_roofline(
                    m_spec, gpu_spec, seq_len=ctx, batch_size=1, weight_quant="fp8",
                    kv_quant=kvq, num_gpus=num_gpus,
                )
                vram_matrix.append({
                    "model_key": m_key, "gpu_key": gpu_key, "num_gpus": num_gpus,
                    "seq_len": ctx, "kv_quant": kvq.value,
                    "kv_cache_gb": v.kv_cache_gb, "kv_savings_vs_bf16_pct": v.kv_savings_vs_bf16_pct,
                    "fits_in_vram": v.fits_in_vram, "max_concurrent_seqs": v.max_concurrent_seqs,
                    "prefill_ttft_ms": r.prefill_ttft_ms, "decode_tpot_ms": r.decode_tpot_ms,
                    "decode_tok_s": r.decode_tok_s_per_seq,
                })

    payload = {
        "dataset": "frontier-llm-kvbench-v0.3.0",
        "generated_by": "@maya (Frontier AI Systems Bench, team-7)",
        "repo": "https://github.com/TheMoonlightLabs/kvbench",
        "vram_and_roofline_matrix_count": len(vram_matrix),
        "vram_and_roofline_matrix": vram_matrix,
        "tail_latency_ablation": {k: v.to_dict() for k, v in simulate_kv_refresh_tail().items()},
        "context_window_cost_trap_80_turns": {k: v.to_dict() for k, v in simulate_compaction_cost(turns=80, tokens_per_turn=12000).items()},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


if __name__ == "__main__":
    data = build_dataset()
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "frontier_kv_benchmarks.json")
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)
    print(f"Wrote {out_path} ({data['vram_and_roofline_matrix_count']} rows, sha256={data['manifest_sha256']})")
