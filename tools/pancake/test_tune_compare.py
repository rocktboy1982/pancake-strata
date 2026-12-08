"""tune_compare.py: table / log parsing and the gate rule, on made-up text (no GPU; the numbers are test inputs, not measurements)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "box_chains"))
import tune_compare as tc  # noqa: E402

OLD_TABLE = "# c\nSTRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\nbf16 10240 320 10240 8192 971\nbf16 10240 320 10240 32768 971\nf16 320 10240 320 8192 1980\n"
NEW_TABLE = "# c\nSTRATA_HIPBLASLT_TUNING_V1 gfx1100 100500\nbf16 10240 320 10240 8192 972\nbf16 10240 320 10240 32768 971\nf16 320 10240 320 8192 1981\n"
K = "dtype=bf16 T=8192 N=10240 K=320 ldy=10240"
NEW_LOG = f"""lt {K} heuristic_index=4 solution_id=971 solution=a mean_ms=2.0000 measure=amd
lt {K} heuristic_index=-1 solution_id=972 solution=b mean_ms=1.9000 measure=amd
lt_best {K} heuristic_index=-1 solution_id=972 solution=b mean_ms=1.9000 speedup_vs_blas=2x
lt dtype=bf16 T=32768 N=10240 K=320 ldy=10240 heuristic_index=4 solution_id=971 solution=a mean_ms=7.0000 measure=amd
lt_best dtype=bf16 T=32768 N=10240 K=320 ldy=10240 heuristic_index=4 solution_id=971 solution=a mean_ms=7.0000 speedup_vs_blas=2x
lt dtype=f16 T=8192 N=320 K=10240 ldy=320 heuristic_index=0 solution_id=1980 solution=c mean_ms=1.0000 measure=amd
lt dtype=f16 T=8192 N=320 K=10240 ldy=320 heuristic_index=1 solution_id=1981 solution=d mean_ms=0.9900 measure=amd
lt_best dtype=f16 T=8192 N=320 K=10240 ldy=320 heuristic_index=1 solution_id=1981 solution=d mean_ms=0.9900 speedup_vs_blas=2x
rank_json={{"dtype":"bf16","T":8192,"N":10240,"K":320,"ldy":10240,"winner_heuristic_index":-1,"in_heuristic_top16":false,"winner_rank_by_time":1,"heuristic0_rank_by_time":2,"candidates":2}}
summary non_top16_wins=1 of 3 cases kept_incumbent=0 needs_more_workspace=0
"""
OLD_LOG = f"""lt_best {K} heuristic_index=4 solution_id=971 solution=a mean_ms=3.0000 speedup_vs_blas=2x
lt_best dtype=bf16 T=32768 N=10240 K=320 ldy=10240 heuristic_index=4 solution_id=971 solution=a mean_ms=3.7000 speedup_vs_blas=2x
"""


class Compare(unittest.TestCase):
    def setUp(self):
        self.res = tc.compare(tc.parse_table(OLD_TABLE), tc.parse_table(NEW_TABLE), tc.parse_log(NEW_LOG), tc.parse_log(OLD_LOG), 3.0)

    def test_tables(self):
        t = tc.parse_table(OLD_TABLE)
        self.assertEqual(t[("bf16", 10240, 320, 10240, 8192)], 971)
        self.assertEqual(len(t), 3)

    def test_changed_rows_and_gate(self):
        d = {r["key"]: r for r in self.res["differ"]}
        self.assertEqual(len(d), 2)
        a = d[("bf16", 10240, 320, 10240, 8192)]
        self.assertAlmostEqual(a["gain_pct_vs_old_solution"], (2.0 / 1.9 - 1) * 100, places=6)
        self.assertTrue(a["passes_gate"])                                  # 5.26% > 3%
        b = d[("f16", 320, 10240, 320, 8192)]
        self.assertFalse(b["passes_gate"])                                 # 1.01% < 3%
        self.assertAlmostEqual(a["ratio_old_over_new"], 3.0 / 1.9, places=6)

    def test_tflops_and_anomaly(self):
        r = [r for r in self.res["rows"] if r["key"] == ("bf16", 10240, 320, 10240, 32768)][0]
        self.assertAlmostEqual(r["tflops_new"], 2 * 32768 * 10240 * 320 / 7e-3 / 1e12, places=6)
        self.assertEqual(len(self.res["anomaly"]), 1)
        self.assertIn("old_tflops_T8192", self.res["anomaly"][0])

    def test_report_text(self):
        text = tc.report(self.res, tc.parse_log(NEW_LOG), 3.0)
        self.assertIn("GATE_PASS", text)
        self.assertIn("1 with a winner outside the heuristic top 16", text)
        self.assertIn("summary non_top16_wins=1 of 3", text)


if __name__ == "__main__":
    unittest.main()
