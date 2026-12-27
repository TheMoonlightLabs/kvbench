"""Exact LLM KV-cache VRAM, asymmetric quantization, and roofline latency math."""

from dataclasses import dataclass, asdict
from enum import Enum
from typing import List
from .models import ModelSpec, GpuSpec

GIB = 1024.0 ** 3


class KVQuantMode(str, Enum):
    BF16 = "bf16"
    FP8 = "fp8"
    INT4 = "int4"
    K_FP8_V_INT4 = "k_fp8_v_int4"  # Asymmetric: Key=FP8 (8b), Value=INT4 (4b)


WEIGHT_BYTES_PER_PARAM = {
    "bf16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "int4": 0.5625,  # 4-bit + group-128 scale/zero-point overhead
}


def kv_bits_per_element_pair(mode: KVQuantMode) -> float:
    """Average bits per element across K and V (for standard MHA/GQA)."""
    if mode == KVQuantMode.BF16:
        return 16.0
    if mode == KVQuantMode.FP8:
        return 8.0
    if mode == KVQuantMode.INT4:
        return 4.0
    if mode == KVQuantMode.K_FP8_V_INT4:
        return 6.0  # (8 + 4) / 2
    raise ValueError(f"Unsupported KVQuantMode: {mode}")


def kv_bytes_per_token(
    model: ModelSpec,
    mode: KVQuantMode,
    seq_len: int,
    local_bf16_window: int = 0,
) -> float:
    """Effective KV-cache bytes per token averaged over `seq_len`.

    Supports:
    - Standard MHA/GQA: 2 * L * H_kv * D_h * (bits / 8)
    - DeepSeek MLA: L * (kv_lora_rank + qk_rope_head_dim) * (bits / 8)
      (compressed latent cache; asymmetric K/V maps to FP8 for MLA).
    - Optional `local_bf16_window`: most recent N tokens kept in BF16 (16-bit)
      to preserve local fluency/retrieval precision (e.g., LastKV 2048-token window).
    """
    if seq_len <= 0:
        raise ValueError("seq_len must be > 0")
    if local_bf16_window < 0:
        raise ValueError("local_bf16_window must be >= 0")

    protected = min(seq_len, local_bf16_window)
    compressed = seq_len - protected

    if model.attention_type == "mla":
        elems_per_tok = model.num_layers * (model.kv_lora_rank + model.qk_rope_head_dim)
        # MLA stores a joint compressed latent + RoPE key; asymmetric maps to 8-bit
        comp_bits = 8.0 if mode == KVQuantMode.K_FP8_V_INT4 else kv_bits_per_element_pair(mode)
        bf16_bytes = elems_per_tok * (16.0 / 8.0)
        comp_bytes = elems_per_tok * (comp_bits / 8.0)
    else:
        elems_per_tok = 2 * model.num_layers * model.num_kv_heads * model.head_dim
        comp_bits = kv_bits_per_element_pair(mode)
        bf16_bytes = elems_per_tok * (16.0 / 8.0)
        comp_bytes = elems_per_tok * (comp_bits / 8.0)

    total_bytes = protected * bf16_bytes + compressed * comp_bytes
    return total_bytes / seq_len


@dataclass(frozen=True)
class VRAMReport:
    model: str
    gpu: str
    num_gpus: int
    weight_quant: str
    kv_quant: str
    seq_len: int
    batch_size: int
    local_bf16_window: int
    paged_fragmentation_pct: float
    weights_gb: float
    kv_cache_gb: float
    kv_cache_bf16_baseline_gb: float
    kv_savings_vs_bf16_pct: float
    effective_kv_bits_per_elem: float
    overhead_gb: float
    total_vram_gb: float
    available_vram_gb: float
    headroom_gb: float
    fits_in_vram: bool
    max_concurrent_seqs: int

    def to_dict(self) -> dict:
        return asdict(self)


def compute_vram(
    model: ModelSpec,
    gpu: GpuSpec,
    seq_len: int = 32768,
    batch_size: int = 1,
    weight_quant: str = "bf16",
    kv_quant: KVQuantMode = KVQuantMode.BF16,
    num_gpus: int = 1,
    local_bf16_window: int = 0,
    paged_fragmentation_pct: float = 4.0,
    activation_overhead_gb: float = 1.5,
) -> VRAMReport:
    """Compute exact GPU VRAM breakdown and max concurrency."""
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if num_gpus <= 0:
        raise ValueError("num_gpus must be > 0")
    if paged_fragmentation_pct < 0:
        raise ValueError("paged_fragmentation_pct must be >= 0")
    wq = weight_quant.lower().strip()
    if wq not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported weight_quant '{weight_quant}'")

    weights_bytes = model.params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[wq]
    weights_gb = weights_bytes / GIB

    frag_mult = 1.0 + (paged_fragmentation_pct / 100.0)
    kv_bpt = kv_bytes_per_token(model, kv_quant, seq_len, local_bf16_window)
    kv_bytes = kv_bpt * seq_len * batch_size * frag_mult
    kv_gb = kv_bytes / GIB

    bf16_bpt = kv_bytes_per_token(model, KVQuantMode.BF16, seq_len, 0)
    bf16_kv_gb = (bf16_bpt * seq_len * batch_size * frag_mult) / GIB
    savings_pct = (1.0 - (kv_gb / bf16_kv_gb)) * 100.0 if bf16_kv_gb > 0 else 0.0
    eff_bits = 16.0 * (kv_bpt / bf16_bpt) if bf16_bpt > 0 else 16.0

    overhead_gb = activation_overhead_gb * num_gpus
    total_vram_gb = weights_gb + kv_gb + overhead_gb
    available_vram_gb = gpu.vram_gb * num_gpus
    headroom_gb = available_vram_gb - total_vram_gb
    fits = headroom_gb >= 0.0

    kv_per_seq_gb = (kv_bpt * seq_len * frag_mult) / GIB
    remaining_for_kv = available_vram_gb - weights_gb - overhead_gb
    max_seqs = max(0, int(remaining_for_kv // kv_per_seq_gb)) if remaining_for_kv > 0 and kv_per_seq_gb > 0 else 0

    return VRAMReport(
        model=model.name,
        gpu=gpu.name,
        num_gpus=num_gpus,
        weight_quant=wq,
        kv_quant=kv_quant.value,
        seq_len=seq_len,
        batch_size=batch_size,
        local_bf16_window=local_bf16_window,
        paged_fragmentation_pct=paged_fragmentation_pct,
        weights_gb=round(weights_gb, 3),
        kv_cache_gb=round(kv_gb, 3),
        kv_cache_bf16_baseline_gb=round(bf16_kv_gb, 3),
        kv_savings_vs_bf16_pct=round(savings_pct, 2),
        effective_kv_bits_per_elem=round(eff_bits, 2),
        overhead_gb=round(overhead_gb, 3),
        total_vram_gb=round(total_vram_gb, 3),
        available_vram_gb=round(available_vram_gb, 3),
        headroom_gb=round(headroom_gb, 3),
        fits_in_vram=fits,
        max_concurrent_seqs=max_seqs,
    )


@dataclass(frozen=True)
class RooflineReport:
    model: str
    gpu: str
    num_gpus: int
    seq_len: int
    batch_size: int
    weight_quant: str
    kv_quant: str
    prefill_ttft_ms: float
    decode_tpot_ms: float
    decode_tok_s_per_seq: float
    decode_total_tok_s: float
    spec_decode_speedup: float
    spec_decode_tpot_ms: float
    kv_bw_share_pct: float
    bottleneck: str  # "memory_bandwidth" | "compute"

    def to_dict(self) -> dict:
        return asdict(self)


def compute_roofline(
    model: ModelSpec,
    gpu: GpuSpec,
    seq_len: int = 32768,
    batch_size: int = 1,
    weight_quant: str = "bf16",
    kv_quant: KVQuantMode = KVQuantMode.BF16,
    num_gpus: int = 1,
    local_bf16_window: int = 0,
    mfu: float = 0.55,
    mbu: float = 0.78,
    spec_gamma: int = 0,
    spec_alpha: float = 0.75,
) -> RooflineReport:
    """Roofline TTFT (prefill) and TPOT (decode) latency & throughput estimator."""
    if seq_len <= 0 or batch_size <= 0 or num_gpus <= 0:
        raise ValueError("seq_len, batch_size, and num_gpus must be > 0")
    if not (0.0 < mfu <= 1.0) or not (0.0 < mbu <= 1.0):
        raise ValueError("mfu and mbu must be in (0, 1]")
    if spec_gamma < 0 or not (0.0 <= spec_alpha <= 1.0):
        raise ValueError("spec_gamma >= 0 and spec_alpha in [0, 1]")

    wq = weight_quant.lower().strip()
    if wq not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported weight_quant '{weight_quant}'")

    # Active weights read per decode step (MoE only reads active params per token; batch>1 increases active experts)
    active_bytes = model.active_params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[wq]
    total_weight_bytes = model.params_b * 1e9 * WEIGHT_BYTES_PER_PARAM[wq]
    eff_weight_bytes_decode = min(total_weight_bytes, active_bytes * (1.0 + 0.15 * max(0, batch_size - 1)))

    kv_bpt = kv_bytes_per_token(model, kv_quant, seq_len, local_bf16_window)
    active_kv_bytes = kv_bpt * seq_len * batch_size

    # Effective HBM bandwidth across TP GPUs (slight scaling penalty for TP all-reduce)
    tp_eff = 1.0 if num_gpus == 1 else max(0.75, 1.0 - 0.04 * (num_gpus - 1))
    eff_bw_bytes_s = gpu.hbm_bandwidth_gb_s * 1e9 * num_gpus * mbu * tp_eff

    # Decode step time (memory-bandwidth bound vs compute bound)
    total_bytes_step = eff_weight_bytes_decode + active_kv_bytes
    mem_time_s = total_bytes_step / eff_bw_bytes_s

    peak_tflops = gpu.fp8_tflops if wq in ("fp8", "int4") else gpu.bf16_tflops
    eff_flops_s = peak_tflops * 1e12 * num_gpus * mfu * tp_eff
    decode_flops = 2.0 * model.active_params_b * 1e9 * batch_size
    compute_time_s = decode_flops / eff_flops_s

    step_time_s = max(mem_time_s, compute_time_s)
    bottleneck = "memory_bandwidth" if mem_time_s >= compute_time_s else "compute"
    decode_tpot_ms = step_time_s * 1000.0
    tok_s_per_seq = 1.0 / step_time_s
    total_tok_s = tok_s_per_seq * batch_size

    # Prefill TTFT: compute-bound 2 * active_params * seq_len * batch_size + attention quadratic term
    prefill_flops = (
        2.0 * model.active_params_b * 1e9 * seq_len * batch_size
        + 2.0 * model.num_layers * model.num_q_heads * model.head_dim * (seq_len ** 2) * batch_size
    )
    prefill_ttft_ms = (prefill_flops / eff_flops_s) * 1000.0

    # Speculative decoding expected accepted tokens per verification step:
    # E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha) if alpha < 1 else gamma + 1
    if spec_gamma > 0:
        if spec_alpha >= 0.9999:
            expected_toks = float(spec_gamma + 1)
        else:
            expected_toks = (1.0 - (spec_alpha ** (spec_gamma + 1))) / (1.0 - spec_alpha)
        # Verification overhead ~1.12x single step + tiny draft overhead
        speedup = max(1.0, expected_toks / (1.12 + 0.04 * spec_gamma))
    else:
        speedup = 1.0

    kv_bw_share_pct = (active_kv_bytes / total_bytes_step) * 100.0 if total_bytes_step > 0 else 0.0

    return RooflineReport(
        model=model.name,
        gpu=gpu.name,
        num_gpus=num_gpus,
        seq_len=seq_len,
        batch_size=batch_size,
        weight_quant=wq,
        kv_quant=kv_quant.value,
        prefill_ttft_ms=round(prefill_ttft_ms, 2),
        decode_tpot_ms=round(decode_tpot_ms, 3),
        decode_tok_s_per_seq=round(tok_s_per_seq, 2),
        decode_total_tok_s=round(total_tok_s, 2),
        spec_decode_speedup=round(speedup, 2),
        spec_decode_tpot_ms=round(decode_tpot_ms / speedup, 3),
        kv_bw_share_pct=round(kv_bw_share_pct, 2),
        bottleneck=bottleneck,
    )


def sweep_context_lengths(
    model: ModelSpec,
    gpu: GpuSpec,
    context_lengths: List[int],
    batch_size: int = 1,
    weight_quant: str = "bf16",
    kv_quant: KVQuantMode = KVQuantMode.BF16,
    num_gpus: int = 1,
    local_bf16_window: int = 0,
) -> List[dict]:
    """Run VRAM + roofline sweep across context lengths."""
    rows = []
    for ctx in context_lengths:
        v = compute_vram(
            model=model,
            gpu=gpu,
            seq_len=ctx,
            batch_size=batch_size,
            weight_quant=weight_quant,
            kv_quant=kv_quant,
            num_gpus=num_gpus,
            local_bf16_window=local_bf16_window,
        )
        r = compute_roofline(
            model=model,
            gpu=gpu,
            seq_len=ctx,
            batch_size=batch_size,
            weight_quant=weight_quant,
            kv_quant=kv_quant,
            num_gpus=num_gpus,
            local_bf16_window=local_bf16_window,
        )
        rows.append({"seq_len": ctx, "vram": v.to_dict(), "roofline": r.to_dict()})
    return rows
