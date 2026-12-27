"""Zero-dependency CLI for kvbench."""

import argparse
import json
import sys
from typing import List, Optional

from .models import MODELS, GPUS, get_model, get_gpu
from .calculator import KVQuantMode, compute_vram, compute_roofline, sweep_context_lengths
from .bench import BenchConfig, run_benchmark, run_mock_benchmark
from .tail_latency import simulate_kv_refresh_tail
from .context_audit import lint_context_file, simulate_compaction_cost


def _print_output(data: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        for k, v in data.items():
            print(f"{k}: {v}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kvbench",
        description="Frontier LLM KV-Cache VRAM, Asymmetric Quantization & Roofline Benchmarker",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # catalog
    p_cat = sub.add_parser("catalog", help="List built-in frontier models and GPUs")
    p_cat.add_argument("--json", action="store_true", dest="as_json")

    # vram
    p_vram = sub.add_parser("vram", help="Calculate exact KV-cache & total GPU VRAM")
    p_vram.add_argument("--model", required=True)
    p_vram.add_argument("--gpu", required=True)
    p_vram.add_argument("--seq-len", type=int, default=32768)
    p_vram.add_argument("--batch-size", type=int, default=1)
    p_vram.add_argument("--weight-quant", default="bf16", choices=["bf16", "fp16", "fp8", "int4"])
    p_vram.add_argument("--kv-quant", default="bf16", choices=[m.value for m in KVQuantMode])
    p_vram.add_argument("--num-gpus", type=int, default=1)
    p_vram.add_argument("--local-bf16-window", type=int, default=0)
    p_vram.add_argument("--json", action="store_true", dest="as_json")

    # roofline
    p_roof = sub.add_parser("roofline", help="Estimate prefill TTFT & decode TPOT/tok/s roofline")
    p_roof.add_argument("--model", required=True)
    p_roof.add_argument("--gpu", required=True)
    p_roof.add_argument("--seq-len", type=int, default=32768)
    p_roof.add_argument("--batch-size", type=int, default=1)
    p_roof.add_argument("--weight-quant", default="bf16", choices=["bf16", "fp16", "fp8", "int4"])
    p_roof.add_argument("--kv-quant", default="bf16", choices=[m.value for m in KVQuantMode])
    p_roof.add_argument("--num-gpus", type=int, default=1)
    p_roof.add_argument("--local-bf16-window", type=int, default=0)
    p_roof.add_argument("--spec-gamma", type=int, default=0)
    p_roof.add_argument("--spec-alpha", type=float, default=0.75)
    p_roof.add_argument("--json", action="store_true", dest="as_json")

    # sweep
    p_sweep = sub.add_parser("sweep", help="Sweep VRAM + roofline across context lengths")
    p_sweep.add_argument("--model", required=True)
    p_sweep.add_argument("--gpu", required=True)
    p_sweep.add_argument("--contexts", default="4096,16384,32768,65536,131072")
    p_sweep.add_argument("--batch-size", type=int, default=1)
    p_sweep.add_argument("--weight-quant", default="bf16", choices=["bf16", "fp16", "fp8", "int4"])
    p_sweep.add_argument("--kv-quant", default="k_fp8_v_int4", choices=[m.value for m in KVQuantMode])
    p_sweep.add_argument("--num-gpus", type=int, default=1)
    p_sweep.add_argument("--local-bf16-window", type=int, default=2048)
    p_sweep.add_argument("--json", action="store_true", dest="as_json")

    # bench
    p_bench = sub.add_parser("bench", help="Run reproducible OpenAI-compatible SSE streaming benchmark")
    p_bench.add_argument("--url", default="")
    p_bench.add_argument("--model", default="mock-llm")
    p_bench.add_argument("--max-tokens", type=int, default=64)
    p_bench.add_argument("--num-requests", type=int, default=4)
    p_bench.add_argument("--concurrency", type=int, default=2)
    p_bench.add_argument("--api-key", default=None)
    p_bench.add_argument("--mock", action="store_true", help="Run against in-process SSE mock server")
    p_bench.add_argument("--json", action="store_true", dest="as_json")

    # tail-sim
    p_tail = sub.add_parser("tail-sim", help="Simulate bunched vs staggered vs async-prefetch KV refresh p99 latency")
    p_tail.add_argument("--num-layers", type=int, default=32)
    p_tail.add_argument("--decode-steps", type=int, default=256)
    p_tail.add_argument("--refresh-interval", type=int, default=32)
    p_tail.add_argument("--base-step-ms", type=float, default=10.75)
    p_tail.add_argument("--layer-refresh-ms", type=float, default=2.25)
    p_tail.add_argument("--json", action="store_true", dest="as_json")

    # ctx-audit
    p_ctx = sub.add_parser("ctx-audit", help="Lint CLAUDE.md/AGENTS.md truncation & simulate compaction cost trap")
    p_ctx.add_argument("--file", default="", help="Optional context file path to lint for >2KB SessionStart truncation")
    p_ctx.add_argument("--turns", type=int, default=80)
    p_ctx.add_argument("--tokens-per-turn", type=int, default=12000)
    p_ctx.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)

    if args.cmd == "catalog":
        out = {
            "models": {k: v.to_dict() for k, v in MODELS.items()},
            "gpus": {k: v.to_dict() for k, v in GPUS.items()},
        }
        if args.as_json:
            print(json.dumps(out, indent=2, sort_keys=True))
        else:
            print("Models:", ", ".join(sorted(MODELS)))
            print("GPUs:", ", ".join(sorted(GPUS)))
        return 0

    if args.cmd == "vram":
        rep = compute_vram(
            model=get_model(args.model),
            gpu=get_gpu(args.gpu),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            weight_quant=args.weight_quant,
            kv_quant=KVQuantMode(args.kv_quant),
            num_gpus=args.num_gpus,
            local_bf16_window=args.local_bf16_window,
        )
        _print_output(rep.to_dict(), args.as_json)
        return 0

    if args.cmd == "roofline":
        rep = compute_roofline(
            model=get_model(args.model),
            gpu=get_gpu(args.gpu),
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            weight_quant=args.weight_quant,
            kv_quant=KVQuantMode(args.kv_quant),
            num_gpus=args.num_gpus,
            local_bf16_window=args.local_bf16_window,
            spec_gamma=args.spec_gamma,
            spec_alpha=args.spec_alpha,
        )
        _print_output(rep.to_dict(), args.as_json)
        return 0

    if args.cmd == "sweep":
        ctxs = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
        rows = sweep_context_lengths(
            model=get_model(args.model),
            gpu=get_gpu(args.gpu),
            context_lengths=ctxs,
            batch_size=args.batch_size,
            weight_quant=args.weight_quant,
            kv_quant=KVQuantMode(args.kv_quant),
            num_gpus=args.num_gpus,
            local_bf16_window=args.local_bf16_window,
        )
        if args.as_json:
            print(json.dumps({"rows": rows}, indent=2, sort_keys=True))
        else:
            print("| seq_len | kv_gb | total_gb | fits | max_seqs | ttft_ms | tpot_ms | tok/s |")
            print("|---:|---:|---:|:---:|---:|---:|---:|---:|")
            for row in rows:
                v, r = row["vram"], row["roofline"]
                print(
                    f"| {row['seq_len']} | {v['kv_cache_gb']} | {v['total_vram_gb']} | "
                    f"{'YES' if v['fits_in_vram'] else 'NO'} | {v['max_concurrent_seqs']} | "
                    f"{r['prefill_ttft_ms']} | {r['decode_tpot_ms']} | {r['decode_total_tok_s']} |"
                )
        return 0

    if args.cmd == "bench":
        if args.mock:
            res = run_mock_benchmark(
                num_requests=args.num_requests,
                concurrency=args.concurrency,
                tokens_per_req=min(args.max_tokens, 16),
            )
        else:
            if not args.url:
                parser.error("--url is required unless --mock is specified")
            res = run_benchmark(
                BenchConfig(
                    url=args.url,
                    model=args.model,
                    max_tokens=args.max_tokens,
                    num_requests=args.num_requests,
                    concurrency=args.concurrency,
                    api_key=args.api_key,
                )
            )
        _print_output(res.to_dict(), args.as_json)
        return 0

    if args.cmd == "tail-sim":
        reps = simulate_kv_refresh_tail(
            num_layers=args.num_layers,
            decode_steps=args.decode_steps,
            refresh_interval=args.refresh_interval,
            base_step_ms=args.base_step_ms,
            layer_refresh_ms=args.layer_refresh_ms,
        )
        out = {k: v.to_dict() for k, v in reps.items()}
        if args.as_json:
            print(json.dumps(out, indent=2, sort_keys=True))
        else:
            print("| strategy | p50_ms | p95_ms | p99_ms | max_ms | p99_speedup |")
            print("|:---|---:|---:|---:|---:|---:|")
            for k in ("bunched", "staggered", "async_prefetch"):
                r = reps[k]
                print(f"| {r.strategy} | {r.p50_ms} | {r.p95_ms} | {r.p99_ms} | {r.max_ms} | {r.p99_vs_bunched_speedup}x |")
        return 0

    if args.cmd == "ctx-audit":
        sim = simulate_compaction_cost(turns=args.turns, tokens_per_turn=args.tokens_per_turn)
        out = {"compaction_sim": {k: v.to_dict() for k, v in sim.items()}}
        if args.file:
            out["file_lint"] = lint_context_file(args.file).to_dict()
        if args.as_json:
            print(json.dumps(out, indent=2, sort_keys=True))
        else:
            if "file_lint" in out:
                fl = out["file_lint"]
                print(f"File: {fl['path']} ({fl['bytes_size']}B, ~{fl['est_tokens']} tok) -> [{fl['severity'].upper()}] {fl['recommendation']}")
            print("| policy | threshold | compactions | peak_ctx | cost_usd | savings_vs_1m |")
            print("|:---|---:|---:|---:|---:|---:|")
            for k in ("no_compact_1m", "auto_compact_400k", "auto_compact_180k"):
                r = sim[k]
                print(f"| {r.policy} | {r.compact_threshold_tokens} | {r.compactions_triggered} | {r.peak_context_tokens} | ${r.total_cost_usd:.2f} | {r.savings_vs_no_compact_pct}% |")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
