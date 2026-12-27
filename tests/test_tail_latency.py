"""Unit tests for staggered vs bunched KV-cache refresh tail-latency simulator."""

import unittest
from kvbench.tail_latency import simulate_kv_refresh_tail


class TestTailLatencySimulator(unittest.TestCase):
    def test_staggered_and_async_slash_p99_vs_bunched(self):
        res = simulate_kv_refresh_tail(
            num_layers=32,
            decode_steps=256,
            refresh_interval=32,
            base_step_ms=10.75,
            layer_refresh_ms=2.25,
            async_overlap_ratio=0.72,
        )
        bunched = res["bunched"]
        staggered = res["staggered"]
        async_pf = res["async_prefetch"]

        # Bunched p99 should be severely spiked (~82.75ms); staggered ~13ms; async ~11.38ms
        self.assertGreater(bunched.p99_ms, 70.0)
        self.assertLess(staggered.p99_ms, bunched.p99_ms / 3.0)
        self.assertLess(async_pf.p99_ms, staggered.p99_ms)
        self.assertGreater(staggered.p99_vs_bunched_speedup, 3.0)
        self.assertGreater(async_pf.p99_vs_bunched_speedup, staggered.p99_vs_bunched_speedup)


if __name__ == "__main__":
    unittest.main()
