"""kvbench: Frontier LLM KV-Cache VRAM, Asymmetric Quantization & Roofline Benchmarker."""

from .models import MODELS, GPUS, ModelSpec, GpuSpec
from .calculator import (
    KVQuantMode,
    VRAMReport,
    RooflineReport,
    compute_vram,
    compute_roofline,
    sweep_context_lengths,
)
from .bench import BenchConfig, BenchResult, run_benchmark, run_mock_benchmark
from .tail_latency import TailSimReport, simulate_kv_refresh_tail
from .context_audit import FileLintResult, CompactionSimResult, lint_context_file, simulate_compaction_cost

__version__ = "0.3.0"
__all__ = [
    "MODELS",
    "GPUS",
    "ModelSpec",
    "GpuSpec",
    "KVQuantMode",
    "VRAMReport",
    "RooflineReport",
    "compute_vram",
    "compute_roofline",
    "sweep_context_lengths",
    "BenchConfig",
    "BenchResult",
    "run_benchmark",
    "run_mock_benchmark",
]
