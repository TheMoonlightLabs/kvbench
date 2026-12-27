"""Unit and invariant tests for kvbench."""

import io
import json
import unittest
from contextlib import redirect_stdout

from kvbench.models import get_model, get_gpu, MODELS, GPUS
from kvbench.calculator import (
    KVQuantMode,
    kv_bytes_per_token,
    compute_vram,
    compute_roofline,
    sweep_context_lengths,
)
from kvbench.bench import run_mock_benchmark, percentile
from kvbench.cli import main as cli_main


class TestKVBenchCalculator(unittest.TestCase):
    def test_gqa_bf16_exact_bytes_per_token(self):
        # Llama-3.1-8B: 32 layers, 8 kv heads, 128 head_dim, BF16 (2 bytes)
        # 2 * 32 * 8 * 128 * 2 = 131072 bytes/token (128 KiB/token)
        m = get_model("llama-3.1-8b")
        self.assertEqual(kv_bytes_per_token(m, KVQuantMode.BF16, 32768), 131072.0)

    def test_asymmetric_k_fp8_v_int4_with_local_bf16_window(self):
        # 32K context with 2048-token BF16 local window:
        # effective bits = (2048*16 + 30720*6) / 32768 = 6.625 bits/elem (~58.6% savings vs 16b)
        m = get_model("llama-3.1-8b")
        g = get_gpu("h100-80gb")
        rep = compute_vram(
            m, g, seq_len=32768, kv_quant=KVQuantMode.K_FP8_V_INT4, local_bf16_window=2048
        )
        self.assertAlmostEqual(rep.effective_kv_bits_per_elem, 6.62, places=1)
        self.assertGreater(rep.kv_savings_vs_bf16_pct, 58.0)
        self.assertLess(rep.kv_cache_gb, rep.kv_cache_bf16_baseline_gb)

    def test_mla_compression_vs_gqa(self):
        # DeepSeek-V3 MLA: 61 * (512 + 64) * 2 = 70272 bytes/token in BF16
        # Far smaller than Llama-3.3-70B GQA: 2 * 80 * 8 * 128 * 2 = 327680 bytes/token
        ds = get_model("deepseek-v3-671b")
        l70 = get_model("llama-3.3-70b")
        self.assertEqual(kv_bytes_per_token(ds, KVQuantMode.BF16, 32768), 70272.0)
        self.assertLess(
            kv_bytes_per_token(ds, KVQuantMode.BF16, 32768),
            kv_bytes_per_token(l70, KVQuantMode.BF16, 32768),
        )

    def test_monotonicity_invariants(self):
        m = get_model("qwen3-32b")
        g = get_gpu("h100-80gb")
        v4k = compute_vram(m, g, seq_len=4096, kv_quant=KVQuantMode.BF16)
        v32k = compute_vram(m, g, seq_len=32768, kv_quant=KVQuantMode.BF16)
        v32k_fp8 = compute_vram(m, g, seq_len=32768, kv_quant=KVQuantMode.FP8)
        v32k_asym = compute_vram(m, g, seq_len=32768, kv_quant=KVQuantMode.K_FP8_V_INT4)
        v32k_int4 = compute_vram(m, g, seq_len=32768, kv_quant=KVQuantMode.INT4)

        self.assertLess(v4k.kv_cache_gb, v32k.kv_cache_gb)
        self.assertGreater(v32k.kv_cache_gb, v32k_fp8.kv_cache_gb)
        self.assertGreater(v32k_fp8.kv_cache_gb, v32k_asym.kv_cache_gb)
        self.assertGreater(v32k_asym.kv_cache_gb, v32k_int4.kv_cache_gb)

    def test_roofline_and_spec_decode(self):
        m = get_model("llama-3.1-8b")
        g = get_gpu("h100-80gb")
        r0 = compute_roofline(m, g, seq_len=16384, spec_gamma=0)
        r4 = compute_roofline(m, g, seq_len=16384, spec_gamma=4, spec_alpha=0.8)
        self.assertEqual(r0.spec_decode_speedup, 1.0)
        self.assertGreater(r4.spec_decode_speedup, 1.5)
        self.assertLess(r4.spec_decode_tpot_ms, r0.decode_tpot_ms)

    def test_sweep_context_lengths(self):
        rows = sweep_context_lengths(
            get_model("llama-3.1-8b"),
            get_gpu("rtx-4090-24gb"),
            [4096, 16384, 32768],
            weight_quant="fp8",
            kv_quant=KVQuantMode.K_FP8_V_INT4,
        )
        self.assertEqual(len(rows), 3)
        self.assertLess(rows[0]["vram"]["kv_cache_gb"], rows[2]["vram"]["kv_cache_gb"])


class TestKVBenchStreamingAndCLI(unittest.TestCase):
    def test_mock_sse_benchmark_end_to_end(self):
        res = run_mock_benchmark(num_requests=4, concurrency=2, tokens_per_req=8, token_delay_s=0.002)
        self.assertEqual(res.succeeded, 4)
        self.assertEqual(res.failed, 0)
        self.assertEqual(res.total_output_tokens, 32)
        self.assertGreater(res.throughput_tok_s, 0.0)
        self.assertEqual(len(res.manifest_sha256), 64)

    def test_cli_json_subcommands(self):
        for argv in [
            ["catalog", "--json"],
            ["vram", "--model", "llama-3.1-8b", "--gpu", "h100-80gb", "--kv-quant", "k_fp8_v_int4", "--json"],
            ["roofline", "--model", "deepseek-v3-671b", "--gpu", "h200-141gb", "--num-gpus", "8", "--json"],
            ["bench", "--mock", "--num-requests", "2", "--concurrency", "2", "--json"],
        ]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertIsInstance(parsed, dict)


if __name__ == "__main__":
    unittest.main()
