#!/usr/bin/env python3
"""Tests of ft_dv2.py (spec filter, minutes, acceptance) and the exact replay of the measured old-vs-new comparison of stage ftval2 (dv_compare.py as it ran on the box).
FIXTURE: testdata/ftval1/ = results/ft-iq2-l1.* (old run, 2026-12-05, old driver) and results/ftval1.* (new run, 2026-12-06, abtest_ft.py).
Run:  python3 test_ft_dv2.py     (or pytest)"""
import contextlib
import copy
import io
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dv_compare as DV    # noqa: E402
import ft_dv2 as V         # noqa: E402

FX = os.path.join(HERE, "testdata", "ftval1")
OLD, NEW = os.path.join(FX, "ft-iq2-l1"), os.path.join(FX, "ftval1")


def run_dv():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = DV.main(["--old", OLD, "--new", NEW, "--old-min", "12.9", "--new-min", "22.5", "--old-drv-min", "12.6", "--new-drv-min", "22.3"])
    return rc, buf.getvalue()


class Replay(unittest.TestCase):
    def test_measured_comparison_is_reproduced_exactly(self):
        rc, out = run_dv()
        self.assertEqual(rc, 0)
        saved = open(os.path.join(FX, "ftval1.dv.txt"), encoding="utf-8").read()
        norm = lambda t: [l.replace(OLD, "OLD").replace(NEW, "NEW") for l in t.strip().splitlines() if not l.startswith("DV_COMPARE")]   # the box paths differ
        self.assertEqual(norm(out), norm(saved))
        last = out.strip().splitlines()[-1]
        self.assertIn("verdicts=DIFF", last)
        self.assertIn("diff_arms=ecap-ref,ecap-ctx8k", last)
        self.assertIn("anchor=BROKEN", last)
        self.assertIn("early_abort=7 early_redo=6", last)

    def test_the_measured_arm_numbers(self):
        o, n = V.load(OLD), V.load(NEW)
        self.assertEqual(o["sum"]["arms"]["ecap-ref"]["verdict"], "PROMOTE")
        self.assertIn("+HIGH", o["sum"]["arms"]["ecap-ref"]["detail"])
        self.assertAlmostEqual(o["sum"]["arms"]["ecap-ref"]["pcts"]["edit"], 47.1, 1)
        self.assertEqual(n["sum"]["arms"]["ecap-ref"]["verdict"], "MIXED")
        self.assertAlmostEqual(n["sum"]["arms"]["ecap-ref"]["pcts"]["longdec32k"], -17.8, 1)
        self.assertAlmostEqual(n["sum"]["arms"]["ecap-ref"]["pcts"]["edit"], 38.3, 1)


class Minutes(unittest.TestCase):
    def test_old_run_minutes(self):
        o = V.load(OLD)
        d = V.durations(o["stdout"], o["jsonl"][-1]["t"])
        self.assertEqual([a for a, _ in d], ["warmup", "base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late", "base-late"])
        self.assertAlmostEqual(sum(s for _, s in d) / 60, 12.6, delta=0.3)          # the stage printed 'driver-only old 12.6'
        same = V.minutes_of(o, {"base", "ecap-ref", "base-late"})
        self.assertGreater(same, 5.5)
        self.assertLess(same, 8.0)

    def test_new_run_minutes_include_the_discarded_loads(self):
        n = V.load(NEW)
        d = V.durations(n["stdout"], n["jsonl"][-1]["t"])
        self.assertEqual(len(d), 12)
        self.assertAlmostEqual(sum(s for _, s in d) / 60, 22.3, delta=0.3)
        waste = sum(s for (a, s), c in zip(d, V.json.load(open(os.path.join(FX, "starts.json")))) if c["outcome"] == "early-abort")
        self.assertEqual(waste, 777.0)


class Judge(unittest.TestCase):
    def setUp(self):
        self.old, self.new = V.load(OLD), V.load(NEW)

    def test_failed_run_is_rejected_with_reasons(self):
        r = V.judge(self.old, self.new)
        self.assertEqual(r["verdict"], "REJECT")
        self.assertFalse(r["checks"]["anchor"])        # ecap-ref MIXED
        self.assertFalse(r["checks"]["no_flip"])       # PROMOTE+HIGH -> MIXED
        self.assertTrue(r["checks"]["no_failed"])      # 7 aborts = NOT-MEASURED (legacy START-FAILED lines reclassified): no start-failed; the lost slot shows as an incomplete arm / minutes
        self.assertFalse(r["checks"]["minutes"])
        self.assertTrue(any("not-measured 7, start-failed 0" in l for l in r["lines"]))

    def test_perfect_rerun_is_accepted(self):
        same = V.minutes_of(self.old, {"base", "ecap-ref", "base-late"})
        r = V.judge(self.old, self.old, new_min=same)
        self.assertEqual(r["verdict"], "ACCEPT", r["lines"])
        r2 = V.judge(self.old, self.old, new_min=same * 1.2)       # more than +10% minutes
        self.assertEqual((r2["verdict"], r2["checks"]["minutes"]), ("REJECT", False))

    def test_anchor_edit_gain_must_exceed_20(self):
        weak = copy.deepcopy(self.old)
        weak["sum"]["arms"]["ecap-ref"]["pcts"]["edit"] = 19.9
        same = V.minutes_of(self.old, {"base", "ecap-ref", "base-late"})
        self.assertFalse(V.judge(self.old, weak, new_min=same)["checks"]["anchor"])

    def test_control_run_separates_box_from_driver(self):
        # the stock driver of the same session fails the same anchor check: the box state, not the driver
        r = V.judge(self.old, self.new, ctl=self.new, ctl_min=9.0)
        self.assertEqual(r["verdict"], "INCONCLUSIVE-BOX")
        ok = V.judge(self.old, self.new, ctl=self.old)
        self.assertEqual(ok["verdict"], "REJECT")                  # the stock run is fine, the new driver is not

    def test_slow_kept_anchor_is_inconclusive_not_rejected(self):
        n = copy.deepcopy(self.new)
        for rec in n["jsonl"]:
            if rec["arm"] == "ecap-ref":
                rec["slow_load"] = 0.67
        r = V.judge(self.old, n)
        self.assertEqual(r["verdict"], "INCONCLUSIVE-REGIME")

    def test_incomplete_run_fails_loudly(self):
        n = copy.deepcopy(self.new)
        n["jsonl"] = [x for x in n["jsonl"] if x["arm"] != "base-late"]
        r = V.judge(self.old, n)
        self.assertFalse(r["checks"]["complete"])


FX3 = os.path.join(HERE, "testdata", "ftval3")
NEW3, CTL3 = os.path.join(FX3, "ftval3"), os.path.join(FX3, "ftval3c")


class Ftval3(unittest.TestCase):
    """The REAL ftval3 data (2026-12-07 14:08-14:32): slow-kept anchors made ecap-ref MUDDY (+13.6) while the same-session stock driver got PROMOTE (+36.4)."""

    def setUp(self):
        self.old, self.new, self.ctl = V.load(OLD), V.load(NEW3), V.load(CTL3)

    def test_real_data_is_regime_inconclusive_with_the_control_minutes_rule(self):
        r = V.judge(self.old, self.new, self.ctl, new_min=11.0, ctl_min=13.1)
        self.assertEqual(r["verdict"], "INCONCLUSIVE-REGIME")
        self.assertEqual(r["checks"], {"anchor": False, "no_flip": False, "no_failed": True, "minutes": True, "complete": True})
        txt = chr(10).join(r["lines"])
        self.assertIn("new MUDDY edit 13.5", txt)
        self.assertIn("FV_CONTROL same-session stock driver: anchor PROMOTE edit 36.3", txt)
        self.assertIn("same-session stock-driver control 13.1 min", txt)
        self.assertTrue(r["lines"][-1].endswith("slow_kept_records=ecap-ref,base-late gate_timeout=0"))
        # against the OLD run's minutes (the retired rule) the same run failed: 11.0 > 7.9
        r_old = V.judge(self.old, self.new, self.ctl, new_min=11.0)
        self.assertFalse(r_old["checks"]["minutes"])

    def test_a_slow_kept_anchor_blocks_accept_even_when_every_check_passes(self):
        n = copy.deepcopy(self.old)
        n["stdout"] = ""
        r = V.judge(self.old, n, new_min=7.0)
        self.assertEqual(r["verdict"], "ACCEPT")
        n["jsonl"][1]["slow_load"] = 0.44          # one record of an anchor/base arm was kept slow
        r = V.judge(self.old, n, new_min=7.0)
        self.assertEqual(r["verdict"], "INCONCLUSIVE-REGIME")

    def test_gate_timeout_is_regime(self):
        n = copy.deepcopy(self.old)
        n["stdout"] = "GATE-TIMEOUT after 900 s and 9 probe(s): waited" + chr(10)
        self.assertEqual(V.judge(self.old, n, new_min=7.0)["verdict"], "INCONCLUSIVE-REGIME")
        self.assertEqual(V.counts(n["stdout"])["gate_timeout"], 1)

    def test_redone_anchor_is_not_a_failure(self):
        n = copy.deepcopy(self.old)
        n["stdout"] = "EARLY-ABORT ecap-ref: pack load 0.48" + chr(10) + "NOT-MEASURED ecap-ref slow load: early abort" + chr(10)
        r = V.judge(self.old, n, new_min=7.0)
        self.assertEqual(r["verdict"], "ACCEPT")                 # redone (the arm has its record): the abort is the policy working
        self.assertIn("not-measured 1, start-failed 0", chr(10).join(r["lines"]))
        n["stdout"] += "START-FAILED ecap-ref start crashed" + chr(10)
        self.assertFalse(V.judge(self.old, n, new_min=7.0)["checks"]["no_failed"])


class Spec(unittest.TestCase):
    def test_mkspec_filters_every_table(self):
        old = json.load(open(os.path.join(FX, "ft-iq2-l1.spec.json")))
        s = V.mkspec(old, ["warmup", "base", "ecap-ref", "base-late"], "/r/ftval3-logs")
        self.assertEqual(list(s["arms"]), ["warmup", "base", "ecap-ref", "base-late"])
        self.assertEqual(s["cases"], old["cases"])                 # the same cases
        self.assertEqual(s["arms"]["ecap-ref"]["env"], old["arms"]["ecap-ref"]["env"])
        self.assertEqual(s["arms"]["ecap-ref"]["config"]["log"], "/r/ftval3-logs/ecap-ref.log")
        self.assertEqual(sorted(s["proof"]), ["base", "base-late", "ecap-ref", "warmup"])
        self.assertEqual(s["classes"], {"ecap-ref": "LOSSY"})
        self.assertEqual([(c["arm"], c["ref"]) for c in s["compare"]], [("ecap-ref", ["base", "base-late"]), ("base-late", ["base"])])
        self.assertEqual([p["arm"] for p in s["predict"]], ["ecap-ref"])
        with self.assertRaises(SystemExit):
            V.mkspec(old, ["base", "nope"], "/x")


if __name__ == "__main__":
    unittest.main(verbosity=1)
