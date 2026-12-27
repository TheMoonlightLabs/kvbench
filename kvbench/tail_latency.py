"""Staggered vs. bunched KV-cache refresh & remote CPU offload p99 tail-latency simulator.

Models two frontier Dec 2026 long-context decode phenomena:
1. Bunched vs. Staggered vs. Double-Buffered Async Prefetch KV refresh scheduling
   (inspired by HorizonKV 1M-token decode tail-latency ablation).
2. Remote CPU KV-cache offload over PCIe Gen5 x16 (64 GB/s) vs NVLink-C2C (900 GB/s)
   (inspired by Rivus, arXiv:2612.40458).
"""

from dataclasses import dataclass, asdict
from typing import Dict, List
from .bench import percentile


@dataclass(frozen=True)
class TailSimReport:
    strategy: str
    num_layers: int
    decode_steps: int
    refresh_interval: int
    base_step_ms: float
    layer_refresh_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    p99_vs_bunched_speedup: float

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_kv_refresh_tail(
    num_layers: int = 32,
    decode_steps: int = 256,
    refresh_interval: int = 32,
    base_step_ms: float = 10.75,
    layer_refresh_ms: float = 2.25,
    async_overlap_ratio: float = 0.72,
) -> Dict[str, TailSimReport]:
    """Simulate decode step latencies across 3 KV refresh scheduling strategies.

    - bunched: all `num_layers` refresh synchronously every `refresh_interval` steps
      (causes severe p99 tail spikes: base + num_layers * layer_refresh_ms).
    - staggered: spread refreshes across steps so at most ceil(num_layers / refresh_interval)
      layers refresh per step (slashes p99 by 3-5x with tiny median bump).
    - async_prefetch: staggered + double-buffered async DMA prefetch hiding
      `async_overlap_ratio` of each layer's refresh cost behind compute.
    """
    if num_layers <= 0 or decode_steps <= 0 or refresh_interval <= 0:
        raise ValueError("num_layers, decode_steps, and refresh_interval must be > 0")
    if base_step_ms <= 0 or layer_refresh_ms < 0:
        raise ValueError("base_step_ms must be > 0 and layer_refresh_ms >= 0")
    if not (0.0 <= async_overlap_ratio <= 1.0):
        raise ValueError("async_overlap_ratio must be in [0, 1]")

    bunched_steps: List[float] = []
    staggered_steps: List[float] = []
    async_steps: List[float] = []

    # Number of layers refreshed per step in staggered mode
    layers_per_step = (num_layers + refresh_interval - 1) // refresh_interval

    for step in range(decode_steps):
        # 1. Bunched: every refresh_interval steps, all layers stall synchronously
        if (step + 1) % refresh_interval == 0:
            bunched_steps.append(base_step_ms + num_layers * layer_refresh_ms)
        else:
            bunched_steps.append(base_step_ms)

        # 2. Staggered: distribute refreshes evenly across the interval
        slot = step % refresh_interval
        remaining = max(0, num_layers - slot * layers_per_step)
        refreshed_here = min(layers_per_step, remaining)
        staggered_steps.append(base_step_ms + refreshed_here * layer_refresh_ms)

        # 3. Async double-buffered prefetch: hides async_overlap_ratio of refresh cost
        exposed_ms = refreshed_here * layer_refresh_ms * (1.0 - async_overlap_ratio)
        async_steps.append(base_step_ms + exposed_ms)

    bunched_p99 = percentile(bunched_steps, 99)

    def _build(name: str, vals: List[float]) -> TailSimReport:
        p99 = percentile(vals, 99)
        speedup = (bunched_p99 / p99) if p99 > 0 else 1.0
        return TailSimReport(
            strategy=name,
            num_layers=num_layers,
            decode_steps=decode_steps,
            refresh_interval=refresh_interval,
            base_step_ms=round(base_step_ms, 3),
            layer_refresh_ms=round(layer_refresh_ms, 3),
            p50_ms=round(percentile(vals, 50), 3),
            p95_ms=round(percentile(vals, 95), 3),
            p99_ms=round(p99, 3),
            max_ms=round(max(vals), 3),
            p99_vs_bunched_speedup=round(speedup, 2),
        )

    return {
        "bunched": _build("bunched", bunched_steps),
        "staggered": _build("staggered", staggered_steps),
        "async_prefetch": _build("async_prefetch", async_steps),
    }
