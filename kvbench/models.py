"""Curated frontier LLM architecture and GPU/accelerator hardware specifications."""

from dataclasses import dataclass, asdict
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_b: float
    active_params_b: float
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    attention_type: str = "gqa"  # "gqa" | "mha" | "mla"
    # DeepSeek MLA fields (used when attention_type == "mla")
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    max_context: int = 131072
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class GpuSpec:
    name: str
    vram_gb: float
    hbm_bandwidth_gb_s: float
    bf16_tflops: float
    fp8_tflops: float
    interconnect_gb_s: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


MODELS: Dict[str, ModelSpec] = {
    "llama-3.1-8b": ModelSpec(
        name="Llama-3.1-8B",
        params_b=8.03,
        active_params_b=8.03,
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        attention_type="gqa",
        max_context=131072,
        notes="GQA 4:1",
    ),
    "llama-3.3-70b": ModelSpec(
        name="Llama-3.3-70B",
        params_b=70.6,
        active_params_b=70.6,
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        attention_type="gqa",
        max_context=131072,
        notes="GQA 8:1",
    ),
    "qwen2.5-72b": ModelSpec(
        name="Qwen2.5-72B",
        params_b=72.7,
        active_params_b=72.7,
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        attention_type="gqa",
        max_context=131072,
        notes="GQA 8:1",
    ),
    "qwen3-32b": ModelSpec(
        name="Qwen3-32B",
        params_b=32.8,
        active_params_b=32.8,
        num_layers=64,
        num_q_heads=64,
        num_kv_heads=8,
        head_dim=128,
        attention_type="gqa",
        max_context=131072,
        notes="GQA 8:1",
    ),
    "deepseek-v3-671b": ModelSpec(
        name="DeepSeek-V3-671B",
        params_b=671.0,
        active_params_b=37.0,
        num_layers=61,
        num_q_heads=128,
        num_kv_heads=128,
        head_dim=128,
        attention_type="mla",
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        max_context=131072,
        notes="MoE (37B active) + Multi-head Latent Attention (MLA: 512+64 latent)",
    ),
    "mistral-large-123b": ModelSpec(
        name="Mistral-Large-123B",
        params_b=123.0,
        active_params_b=123.0,
        num_layers=88,
        num_q_heads=96,
        num_kv_heads=8,
        head_dim=128,
        attention_type="gqa",
        max_context=131072,
        notes="GQA 12:1",
    ),
}

GPUS: Dict[str, GpuSpec] = {
    "h100-80gb": GpuSpec(
        name="NVIDIA H100 SXM 80GB",
        vram_gb=80.0,
        hbm_bandwidth_gb_s=3350.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        interconnect_gb_s=900.0,
        notes="Hopper HBM3",
    ),
    "h200-141gb": GpuSpec(
        name="NVIDIA H200 SXM 141GB",
        vram_gb=141.0,
        hbm_bandwidth_gb_s=4800.0,
        bf16_tflops=989.0,
        fp8_tflops=1979.0,
        interconnect_gb_s=900.0,
        notes="Hopper HBM3e",
    ),
    "b200-192gb": GpuSpec(
        name="NVIDIA B200 SXM 192GB",
        vram_gb=192.0,
        hbm_bandwidth_gb_s=8000.0,
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        interconnect_gb_s=1800.0,
        notes="Blackwell HBM3e",
    ),
    "a100-80gb": GpuSpec(
        name="NVIDIA A100 SXM 80GB",
        vram_gb=80.0,
        hbm_bandwidth_gb_s=2039.0,
        bf16_tflops=312.0,
        fp8_tflops=312.0,
        interconnect_gb_s=600.0,
        notes="Ampere HBM2e",
    ),
    "l40s-48gb": GpuSpec(
        name="NVIDIA L40S 48GB",
        vram_gb=48.0,
        hbm_bandwidth_gb_s=864.0,
        bf16_tflops=362.0,
        fp8_tflops=733.0,
        interconnect_gb_s=64.0,
        notes="Ada PCIe GDDR6",
    ),
    "rtx-4090-24gb": GpuSpec(
        name="NVIDIA RTX 4090 24GB",
        vram_gb=24.0,
        hbm_bandwidth_gb_s=1008.0,
        bf16_tflops=165.0,
        fp8_tflops=330.0,
        interconnect_gb_s=64.0,
        notes="Ada Consumer GDDR6X",
    ),
    "m4-max-128gb": GpuSpec(
        name="Apple M4 Max 128GB",
        vram_gb=128.0,
        hbm_bandwidth_gb_s=546.0,
        bf16_tflops=54.0,
        fp8_tflops=54.0,
        interconnect_gb_s=0.0,
        notes="Unified Memory (approx 96GB usable GPU)",
    ),
    "m5-ultra-256gb": GpuSpec(
        name="Apple M5 Ultra 256GB",
        vram_gb=256.0,
        hbm_bandwidth_gb_s=819.0,
        bf16_tflops=108.0,
        fp8_tflops=108.0,
        interconnect_gb_s=0.0,
        notes="Unified Memory (sig-016 Mac Studio workstation)",
    ),
    "strix-halo-128gb": GpuSpec(
        name="AMD Strix Halo 128GB (Ryzen AI Max+ 395)",
        vram_gb=128.0,
        hbm_bandwidth_gb_s=256.0,
        bf16_tflops=60.0,
        fp8_tflops=60.0,
        interconnect_gb_s=0.0,
        notes="Unified Memory LPDDR5X-8000 (sig-016 local AI box)",
    ),
}


def get_model(key: str) -> ModelSpec:
    k = key.lower().strip()
    if k not in MODELS:
        raise KeyError(f"Unknown model '{key}'. Available: {', '.join(sorted(MODELS))}")
    return MODELS[k]


def get_gpu(key: str) -> GpuSpec:
    k = key.lower().strip()
    if k not in GPUS:
        raise KeyError(f"Unknown GPU '{key}'. Available: {', '.join(sorted(GPUS))}")
    return GPUS[k]
