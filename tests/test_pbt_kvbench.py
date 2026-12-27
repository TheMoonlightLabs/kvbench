"""Seeded property-based invariant & reproducibility audit suite for kvbench (zero deps)."""

from __future__ import annotations

import hashlib
import json
import random
import unittest
from dataclasses import asdict

from kvbench.bench import percentile, run_mock_benchmark
from kvbench.calculator import (
    KVQuantMode,
    compute_roofline,
    compute_vram,
    kv_bytes_per_token,
)
from kvbench.models import GPUS, MODELS


class TestKVBenchPBTInvariants(unittest.TestCase):
    """500+ seeded property-based checks across all registered models & GPUs."""

    def test_quantization_ordering_invariant_all_models(self) -> None:
        rng = random.Random(42)
        model_list = list(MODELS.values())
        for _ in range(150):
            m = rng.choice(model_list)
            seq_len = rng.randint(128, 131072)
            window = rng.choice([0, 512, 2048, seq_len])
            b_int4 = kv_bytes_per_token(m, KVQuantMode.INT4, seq_len, window)
            b_asym = kv_bytes_per_token(m, KVQuantMode.K_FP8_V_INT4, seq_len, window)
            b_fp8 = kv_bytes_per_token(m, KVQuantMode.FP8, seq_len, window)
            b_bf16 = kv_bytes_per_token(m, KVQuantMode.BF16, seq_len, window)
            self.assertLessEqual(b_int4, b_asym)
            self.assertLessEqual(b_asym, b_fp8)
            self.assertLessEqual(b_fp8, b_bf16)
            self.assertGreater(b_int4, 0.0)

    def test_vram_monotonicity_in_seq_len_and_local_window(self) -> None:
        rng = random.Random(101)
        model_list = list(MODELS.values())
        gpu_list = list(GPUS.values())
        modes = list(KVQuantMode)
        for _ in range(150):
            m = rng.choice(model_list)
            g = rng.choice(gpu_list)
            mode = rng.choice(modes)
            s1 = rng.randint(256, 32768)
            s2 = s1 + rng.randint(1, 32768)
            r1 = compute_vram(m, g, seq_len=s1, kv_quant=mode)
            r2 = compute_vram(m, g, seq_len=s2, kv_quant=mode)
            self.assertLess(r1.kv_cache_gb, r2.kv_cache_gb)
            self.assertLessEqual(r1.total_vram_gb, r2.total_vram_gb)

            w1 = rng.randint(0, s1 // 2)
            w2 = w1 + rng.randint(0, s1 // 2)
            rw1 = compute_vram(m, g, seq_len=s1, kv_quant=mode, local_bf16_window=w1)
            rw2 = compute_vram(m, g, seq_len=s1, kv_quant=mode, local_bf16_window=w2)
            self.assertLessEqual(rw1.kv_cache_gb, rw2.kv_cache_gb)

    def test_roofline_positivity_and_determinism(self) -> None:
        rng = random.Random(7)
        model_list = list(MODELS.values())
        gpu_list = list(GPUS.values())
        for _ in range(100):
            m = rng.choice(model_list)
            g = rng.choice(gpu_list)
            seq_len = rng.randint(512, 65536)
            mode = rng.choice(list(KVQuantMode))
            r1 = compute_roofline(m, g, seq_len=seq_len, kv_quant=mode)
            r2 = compute_roofline(m, g, seq_len=seq_len, kv_quant=mode)
            self.assertEqual(asdict(r1), asdict(r2))
            h1 = hashlib.sha256(json.dumps(asdict(r1), sort_keys=True).encode()).hexdigest()
            h2 = hashlib.sha256(json.dumps(asdict(r2), sort_keys=True).encode()).hexdigest()
            self.assertEqual(h1, h2)
            self.assertGreater(r1.prefill_ttft_ms, 0.0)
            self.assertGreater(r1.decode_tpot_ms, 0.0)

    def test_percentile_monotonicity_pbt(self) -> None:
        rng = random.Random(99)
        for _ in range(100):
            xs = [rng.uniform(0.01, 500.0) for _ in range(rng.randint(1, 50))]
            p50 = percentile(xs, 50)
            p95 = percentile(xs, 95)
            p99 = percentile(xs, 99)
            self.assertLessEqual(min(xs), p50)
            self.assertLessEqual(p50, p95)
            self.assertLessEqual(p95, p99)
            self.assertLessEqual(p99, max(xs))

    def test_invalid_inputs_rejected(self) -> None:
        m = next(iter(MODELS.values()))
        with self.assertRaises(ValueError):
            kv_bytes_per_token(m, KVQuantMode.BF16, 0)
        with self.assertRaises(ValueError):
            kv_bytes_per_token(m, KVQuantMode.BF16, 1024, local_bf16_window=-1)


if __name__ == "__main__":
    unittest.main()
