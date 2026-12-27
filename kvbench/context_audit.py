"""Coding-agent context-window cost-trap simulator & startup-hook truncation linter.

Addresses validated demand signal `sig-010`:
- Silent truncation of CLAUDE.md / AGENTS.md in SessionStart hooks (>2KB limit).
- 1M-window vs 400k auto-compact cost blowup (~30-45% higher spend for identical quality).
"""

from dataclasses import dataclass, asdict
import os
from typing import Dict, List


SESSION_START_SAFE_BYTES = 2048  # 2 KiB silent-truncation cliff reported in SessionStart hooks
CONTEXT_BLOAT_WARN_BYTES = 8192  # 8 KiB warning threshold for always-loaded prompt files


@dataclass(frozen=True)
class FileLintResult:
    path: str
    bytes_size: int
    est_tokens: int
    truncated_at_2kb: bool
    bytes_dropped_at_2kb: int
    severity: str  # "ok" | "warn" | "critical"
    recommendation: str

    def to_dict(self) -> dict:
        return asdict(self)


def lint_context_file(path: str, max_hook_bytes: int = SESSION_START_SAFE_BYTES) -> FileLintResult:
    """Lint a CLAUDE.md / AGENTS.md / .cursorrules file for silent hook truncation & token bloat."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Context file not found: {path}")
    size = os.path.getsize(path)
    est_tokens = max(1, (size + 3) // 4)
    dropped = max(0, size - max_hook_bytes)
    truncated = dropped > 0
    if size > CONTEXT_BLOAT_WARN_BYTES:
        severity = "critical"
        rec = f"Exceeds {CONTEXT_BLOAT_WARN_BYTES}B bloat cap and drops {dropped}B under {max_hook_bytes}B SessionStart hook. Split into lazy-loaded SKILL.md files."
    elif truncated:
        severity = "warn"
        rec = f"Exceeds {max_hook_bytes}B SessionStart hook cap ({dropped}B silently truncated). Trim or move reference docs out of startup prompt."
    else:
        severity = "ok"
        rec = f"Within {max_hook_bytes}B SessionStart safe budget."
    return FileLintResult(
        path=path,
        bytes_size=size,
        est_tokens=est_tokens,
        truncated_at_2kb=truncated,
        bytes_dropped_at_2kb=dropped,
        severity=severity,
        recommendation=rec,
    )


@dataclass(frozen=True)
class CompactionSimResult:
    policy: str
    compact_threshold_tokens: int
    turns: int
    compactions_triggered: int
    peak_context_tokens: int
    total_input_tokens: int
    total_cached_tokens: int
    total_cost_usd: float
    savings_vs_no_compact_pct: float

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_compaction_cost(
    turns: int = 80,
    tokens_per_turn: int = 12000,
    base_prompt_tokens: int = 8000,
    cache_hit_ratio: float = 0.85,
    base_input_usd_per_m: float = 3.0,
    cached_input_usd_per_m: float = 0.30,
    long_ctx_tier_tokens: int = 200000,
    long_ctx_multiplier: float = 2.0,
    compact_summary_tokens: int = 24000,
) -> Dict[str, CompactionSimResult]:
    """Simulate multi-turn coding-agent session cost across compaction thresholds.

    Compares:
    - `no_compact_1m` (1,000,000 token cap)
    - `auto_compact_400k` (400,000 token cap)
    - `auto_compact_180k` (180,000 token cap — stays below 200k long-context pricing cliff)
    """
    if turns <= 0 or tokens_per_turn <= 0:
        raise ValueError("turns and tokens_per_turn must be > 0")

    def _run(policy: str, threshold: int) -> CompactionSimResult:
        ctx = base_prompt_tokens
        peak = ctx
        compactions = 0
        total_in = 0
        total_cached = 0
        total_cost = 0.0

        for _ in range(turns):
            ctx += tokens_per_turn
            if ctx > threshold:
                compactions += 1
                ctx = base_prompt_tokens + compact_summary_tokens + tokens_per_turn
            peak = max(peak, ctx)

            cached = int(ctx * cache_hit_ratio)
            fresh = ctx - cached
            total_in += ctx
            total_cached += cached

            tier_mult = long_ctx_multiplier if ctx > long_ctx_tier_tokens else 1.0
            turn_cost = (
                (fresh / 1e6) * base_input_usd_per_m * tier_mult
                + (cached / 1e6) * cached_input_usd_per_m * tier_mult
            )
            total_cost += turn_cost

        return CompactionSimResult(
            policy=policy,
            compact_threshold_tokens=threshold,
            turns=turns,
            compactions_triggered=compactions,
            peak_context_tokens=peak,
            total_input_tokens=total_in,
            total_cached_tokens=total_cached,
            total_cost_usd=round(total_cost, 2),
            savings_vs_no_compact_pct=0.0,
        )

    raw = {
        "no_compact_1m": _run("no_compact_1m", 1_000_000),
        "auto_compact_400k": _run("auto_compact_400k", 400_000),
        "auto_compact_180k": _run("auto_compact_180k", 180_000),
    }
    baseline = raw["no_compact_1m"].total_cost_usd
    out: Dict[str, CompactionSimResult] = {}
    for k, r in raw.items():
        sav = ((1.0 - (r.total_cost_usd / baseline)) * 100.0) if baseline > 0 else 0.0
        out[k] = CompactionSimResult(
            policy=r.policy,
            compact_threshold_tokens=r.compact_threshold_tokens,
            turns=r.turns,
            compactions_triggered=r.compactions_triggered,
            peak_context_tokens=r.peak_context_tokens,
            total_input_tokens=r.total_input_tokens,
            total_cached_tokens=r.total_cached_tokens,
            total_cost_usd=r.total_cost_usd,
            savings_vs_no_compact_pct=round(sav, 2),
        )
    return out
