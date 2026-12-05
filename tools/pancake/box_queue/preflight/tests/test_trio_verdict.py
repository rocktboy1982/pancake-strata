"""test_trio_verdict.py - the interval rule of lean/nb_trio_sum.py (PC patch 2026-12-05): REGRESS only when the UPPER bound of the arm's interval vs stock is below -3%."""
import json, os, subprocess, sys, tempfile, unittest

PF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(arms):
    fd, p = tempfile.mkstemp(suffix=".jsonl"); os.close(fd)
    with open(p, "w", newline="\n") as f:
        for a, vals in arms.items():
            f.write(json.dumps({"arm": a, "rows": [{"case": "short", "decode_tps": v} for v in vals]}) + "\n")
    out = subprocess.run([sys.executable, "-I", os.path.join(PF, "lean", "nb_trio_sum.py"), p], capture_output=True, text=True).stdout
    os.remove(p)
    return out.strip().splitlines()[-1]


class T(unittest.TestCase):
    base = {"stock": [100, 101, 100, 101], "dev": [100, 101, 100, 101]}

    def test_clear_regress(self):
        self.assertEqual(run(dict(self.base, pos=[90, 91, 90, 91])), "TRIO_VERDICT REGRESS")

    def test_wide_interval_is_noisy_not_regress(self):      # median -47% but the interval reaches far above -3%
        self.assertEqual(run(dict(self.base, pos=[50, 52, 160, 170])), "TRIO_VERDICT NOISY")

    def test_ok(self):
        self.assertEqual(run(dict(self.base, pos=[100, 101, 100, 102])), "TRIO_VERDICT ok")

    def test_single_value_never_a_verdict(self):
        self.assertEqual(run({"stock": [100], "pos": [80], "dev": [100]}), "TRIO_VERDICT NOISY")

    def test_missing_arm(self):
        self.assertTrue(run({"stock": [100, 100], "pos": [100, 100]}).startswith("TRIO_VERDICT INCOMPLETE"))


if __name__ == "__main__":
    unittest.main()
