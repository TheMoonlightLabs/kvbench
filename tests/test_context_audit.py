"""Unit tests for coding-agent context-window cost-trap simulator & file linter."""

import os
import tempfile
import unittest
from kvbench.context_audit import lint_context_file, simulate_compaction_cost


class TestContextAudit(unittest.TestCase):
    def test_lint_context_file_detects_silent_2kb_truncation(self):
        with tempfile.TemporaryDirectory() as td:
            small = os.path.join(td, "SMALL.md")
            large = os.path.join(td, "CLAUDE.md")
            with open(small, "wb") as f:
                f.write(b"a" * 1024)
            with open(large, "wb") as f:
                f.write(b"b" * 12700)

            r_small = lint_context_file(small)
            r_large = lint_context_file(large)

            self.assertEqual(r_small.severity, "ok")
            self.assertFalse(r_small.truncated_at_2kb)
            self.assertEqual(r_small.bytes_dropped_at_2kb, 0)

            self.assertEqual(r_large.severity, "critical")
            self.assertTrue(r_large.truncated_at_2kb)
            self.assertEqual(r_large.bytes_dropped_at_2kb, 12700 - 2048)

    def test_compaction_cost_trap_savings(self):
        res = simulate_compaction_cost(turns=80, tokens_per_turn=12000)
        c1m = res["no_compact_1m"]
        c400k = res["auto_compact_400k"]
        c180k = res["auto_compact_180k"]

        self.assertGreater(c1m.total_cost_usd, c400k.total_cost_usd)
        self.assertGreater(c400k.total_cost_usd, c180k.total_cost_usd)
        self.assertGreater(c400k.savings_vs_no_compact_pct, 25.0)
        self.assertGreater(c180k.savings_vs_no_compact_pct, c400k.savings_vs_no_compact_pct)


if __name__ == "__main__":
    unittest.main()
