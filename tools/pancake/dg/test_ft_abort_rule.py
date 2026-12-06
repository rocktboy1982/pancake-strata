#!/usr/bin/env python3
"""Tests of ft_abort_rule.py and of the early-abort path of abtest_ft2.py.  The FIXTURE is the real stage ftval2 (results/ftval1.*, 2026-12-06 13:03-13:25): testdata/ftval1/.
The 7 start-failed starts of that stage are classified from the saved driver output, and the fixed rule is replayed on the recorded load rates.
Run:  python3 test_ft_abort_rule.py     (or pytest)"""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ft_abort_rule as F   # noqa: E402

FX = os.path.join(HERE, "testdata", "ftval1")
OLD_ABORT_RATES = [0.67, 0.39, 0.45, 0.65, 0.44, 0.41, 0.43]


def fx(name):
    return open(os.path.join(FX, name), encoding="utf-8", errors="replace").read()


def flow(rates, arms, policy, anchors_kept=True):
    """Replay the slot loop of the driver on a recorded stream of load rates: each slot takes the next rate; an ABORT takes the next one for the same slot.
    Returns [(arm, [(rate, action)...])]."""
    it = iter(rates)
    out = []
    for si, arm in enumerate(arms):
        seq = []
        for rate in it:
            action, _ = policy.decide((0, arm, si), arm, rate, 33.02)
            seq.append((rate, action))
            if action != F.ABORT:
                policy.note_kept(arm)
                break
        out.append((arm, seq))
    return out


class T(unittest.TestCase):
    def test_the_seven_start_failed_are_classified(self):
        so = fx("ftval1.stdout")
        st = F.starts_of(so)
        self.assertEqual(len(st), 12)
        ab = [s for s in st if s["outcome"] == "early-abort"]
        self.assertEqual([s["rate"] for s in ab], OLD_ABORT_RATES)
        self.assertEqual([s["arm"] for s in ab], ["ecap-ref"] * 3 + ["base-late"] * 4)
        kept = [s for s in st if s["outcome"] == "kept"]
        self.assertEqual([s["arm"] for s in kept], ["base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late"])
        self.assertTrue(all(s["rate"] >= 0.95 for s in kept))
        c = F.classify(so)
        self.assertEqual((c["kept"], c["early-abort"], c["other-failure"], c["unclassified"]), (5, 7, 0, 0))
        self.assertEqual(c["wasted_s"], 777.0)   # 12.9 min of discarded loads = the whole excess of the stage (22.5 vs 12.9 min)
        # the START-FAILED lines of the stage are exactly those seven aborts (no engine death, no crash, no other start failure)
        sf = F.START_FAILED.findall(so)
        self.assertEqual(len(sf), 7)
        self.assertTrue(all("slow load: early abort" in e for _, e in sf))
        self.assertEqual(len(re.findall(r"^EARLY-REDO ", so, re.M)), 6)   # the 4th abort of base-late hit the redo cap: its slot was lost

    def test_saved_start_table_agrees(self):
        tab = json.load(open(os.path.join(FX, "starts.json")))
        st = F.starts_of(fx("ftval1.stdout"))
        self.assertEqual([(t["rate"], t["outcome"], t["arm"]) for t in tab], [(s["rate"], s["outcome"], s["arm"]) for s in st])
        # none of the seven was healthy and none died: the threshold did not misfire on a healthy start, the POLICY did the damage
        for t in tab:
            if t["outcome"] == "early-abort":
                self.assertLess(t["rate"], 0.8)
            else:
                self.assertGreaterEqual(t["rate"], 0.95)

    def test_old_rule_reproduces_the_seven_aborts_and_the_lost_slot(self):
        old = F.AbortPolicy(rate=0.8, max_slot=99, max_stage=99, max_waste_s=1e12, min_window_s=0, anchor_floor=0)
        res = flow([s["rate"] for s in F.starts_of(fx("ftval1.stdout"))], ["base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late", "base-late"], old)
        n_ab = sum(1 for _, seq in res for _, a in seq if a == F.ABORT)
        self.assertEqual(n_ab, 7)

    def test_fixed_rule_on_the_recorded_rates(self):
        rates = [s["rate"] for s in F.starts_of(fx("ftval1.stdout"))]
        arms = ["base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late", "base-late"]
        p = F.AbortPolicy(rate=0.8, anchors=("ecap-ref",))
        res = flow(rates, arms, p)
        for arm, seq in res:
            self.assertNotEqual(seq[-1][1], F.ABORT, "slot of %s ended on an abort: slot lost" % arm)   # every slot ends with a kept start
            self.assertLessEqual(sum(1 for _, a in seq if a == F.ABORT), 1)                                # at most one discarded start per slot
        self.assertLessEqual(p.aborts, 2)
        self.assertLessEqual(p.waste_s, 300.0)
        # the first start of every anchor/base arm is kept even when slow: ecap-ref (0.67) and base-late (0.95 here) were not aborted
        self.assertEqual(res[1][1][0], (0.67, F.KEEP_SLOW))
        # far fewer discarded loads than the 7 of the old rule
        self.assertLess(p.aborts, 7)

    def test_healthy_starts_are_never_aborted(self):
        p = F.AbortPolicy(rate=0.8)
        for r in (0.8, 0.81, 0.92, 0.95, 0.96, 1.01, 1.07, 1.14):
            self.assertEqual(p.decide(("s", r), "vexp", r, 33.02)[0], F.KEEP)
        self.assertEqual(p.aborts, 0)

    def test_window_floor_budget_cap(self):
        p = F.AbortPolicy(rate=0.8, max_slot=1, max_stage=2, max_waste_s=300, min_window_s=20)
        self.assertEqual(p.decide("a", "vexp", 0.5, 5.0)[0], F.KEEP)              # a 10 s load of a small pack is not 'confirmed slow'
        self.assertEqual(p.decide("a", "vexp", 0.5, 33.02)[0], F.ABORT)           # non-anchor arm, 66 s load
        self.assertEqual(p.decide("a", "vexp", 0.5, 33.02)[0], F.KEEP_SLOW)       # slot cap 1: the redo is kept
        self.assertEqual(p.decide("b", "gx", 0.5, 33.02)[0], F.ABORT)             # stage abort 2
        self.assertEqual(p.decide("c", "gy", 0.5, 33.02)[0], F.KEEP_SLOW)         # stage cap reached
        self.assertEqual(p.aborts, 2)
        q = F.AbortPolicy(rate=0.8, max_stage=9, max_waste_s=100)
        self.assertEqual(q.decide("a", "gx", 0.5, 33.02)[0], F.ABORT)             # 66 s
        self.assertEqual(q.decide("b", "gy", 0.5, 33.02)[0], F.KEEP_SLOW)         # 66 + 66 > 100: time budget
        self.assertIn("EARLY-REPORT aborts=1", q.report())

    def test_anchor_floor_counts_kept_records(self):
        p = F.AbortPolicy(rate=0.8, anchors=("ecap-ref",))
        self.assertEqual(p.decide("s1", "base", 0.4, 33.02)[0], F.KEEP_SLOW)     # base arm, no kept start yet
        p.note_kept("base")
        self.assertEqual(p.decide("s2", "base", 0.4, 33.02)[0], F.ABORT)         # floor reached: a later start of the base may be aborted (one per slot)
        # base-late is an anchor by name and holds 0 kept starts: never aborted
        self.assertEqual(p.decide("s3", "base-late", 0.4, 33.02)[0], F.KEEP_SLOW)
        self.assertEqual(p.decide("s4", "ecap-ref", 0.4, 33.02)[0], F.KEEP_SLOW)
        p.note_kept("ecap-ref")
        self.assertEqual(p.decide("s5", "ecap-ref", 0.4, 33.02)[0], F.ABORT)     # floor reached: now an abort is allowed

    def test_off_and_unknown_rate(self):
        self.assertEqual(F.AbortPolicy(rate=0).decide("a", "x", 0.1, 33.0)[0], F.KEEP)
        self.assertEqual(F.AbortPolicy(rate=0.8).decide("a", "x", None, 33.0)[0], F.KEEP)
        self.assertEqual(F.parse_load("x\nloaded 33.02 GiB at 0.41 GiB/s\nloaded 2.00 GiB at 1.10 GiB/s"), (2.0, 1.10))
        self.assertEqual(F.parse_load("nothing"), (None, None))


def load_driver():
    if not hasattr(os, "sysconf"):
        os.sysconf = lambda name: 100
        os.sysconf_names = {"SC_CLK_TCK": 2}
    path = os.path.join(HERE, "abtest_ft2.py")
    spec = importlib.util.spec_from_file_location("abtest_ft2", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["abtest_ft2"] = mod
    spec.loader.exec_module(mod)
    return mod


class Say:
    def __init__(self):
        self.lines = []

    def __call__(self, m):
        self.lines.append(m)


class Driver(unittest.TestCase):
    """early_abort() of the fixed driver copy, fed with the real load lines of the ftval2 start logs (testdata/ftval1/starts.json)."""

    @classmethod
    def setUpClass(cls):
        try:
            cls.A = load_driver()
        except Exception as e:   # noqa: BLE001  the driver needs a POSIX /proc world on some paths; the policy tests above do not
            raise unittest.SkipTest("driver copy not importable here: %r" % (e,))

    def setUp(self):
        A = self.A
        A.EARLY.clear()
        A.EARLY.update(rate=0.8, retries=1, pause=0.0, interleave=False, aborts=0)
        A.set_policy(rate=0.8, max_slot=1, max_stage=2, max_waste_s=300, min_window_s=20, anchors=("ecap-ref",))
        self.stopped = []
        A.stop_servers = lambda *a, **k: self.stopped.append(1)
        self.log = []
        A.log_lines = lambda p: self.log

    def start(self, slot, arm, rate, gib=33.02):
        self.log[:] = ["noise", "strata generate: loaded %.2f GiB at %g GiB/s" % (gib, rate), "tail"]
        self.A.EARLY["slot"] = slot
        say = Say()
        return self.A.early_abort("x", 0, arm, say), say.lines

    def test_replay_real_starts(self):
        A = self.A
        tab = json.load(open(os.path.join(FX, "starts.json")))
        # slot 1 = ecap-ref (anchor): its first slow start is kept, flagged; ctx8k is no anchor: aborted once, the redo is kept
        ab, lines = self.start((0, "ecap-ref", 1), "ecap-ref", tab[1]["rate"])
        self.assertFalse(ab)
        self.assertTrue(lines[0].startswith("SLOW-KEPT ecap-ref"))
        self.assertEqual(A.EARLY["slow_rate"], 0.67)
        A.POLICY.note_kept("ecap-ref")
        ab, lines = self.start((0, "ecap-ctx8k", 2), "ecap-ctx8k", tab[2]["rate"])
        self.assertTrue(ab)
        self.assertTrue(lines[0].startswith("EARLY-ABORT ecap-ctx8k") and "NOT MEASURED" in lines[0])
        self.assertEqual(self.stopped, [1])
        ab, lines = self.start((0, "ecap-ctx8k", 2), "ecap-ctx8k", tab[3]["rate"])   # the redo of the same slot: kept, never discarded
        self.assertFalse(ab)
        self.assertIn("slot redo cap", lines[0])
        ab, lines = self.start((0, "vexp", 3), "vexp", tab[6]["rate"])
        self.assertFalse(ab)
        self.assertEqual(lines, [])
        self.assertNotIn("slow_rate", A.EARLY)   # a healthy start carries no flag
        self.assertEqual(A.EARLY["aborts"], 1)
        self.assertIn("EARLY-REPORT aborts=1", A.POLICY.report())

    def test_off_means_off(self):
        self.A.EARLY["rate"] = 0.0
        ab, lines = self.start("s", "ecap-ctx8k", 0.3)
        self.assertEqual((ab, lines), (False, []))

    def test_source_prints_not_measured_and_reports(self):
        src = open(os.path.join(HERE, "abtest_ft2.py"), encoding="utf-8").read()
        self.assertEqual(len(re.findall(r'NOT-MEASURED \{(?:sid|arm)\} \{err\}" if "early abort" in err else f"START-FAILED', src)), 2)
        self.assertIn("EARLY-FAIL: no record for arm(s)", src)
        self.assertIn('return 2 if EARLY.get("fail") else None', src)
        self.assertIn('rec["slow_load"] = EARLY["slow_rate"]', src)
        self.assertIn('default=1, help="with --early-abort-load: aborts (then redos) per start slot', src)

    def test_canary_load_half_is_delegated_to_the_policy(self):
        src = open(os.path.join(HERE, "abtest_ft2.py"), encoding="utf-8").read()
        self.assertEqual(src.count('0.0 if EARLY["rate"] > 0 else a.regime_load_min'), 2)
        A = self.A
        import tempfile
        d = tempfile.mkdtemp()
        out = os.path.join(d, "x.out")
        open(os.path.join(d, "x.engine.log"), "w").write("strata generate: loaded 33.02 GiB at 0.41 GiB/s\n")
        self.assertTrue(A.regime_of({"rows": []}, out, 0, 0.8)[0])         # the old canary would discard this kept start
        self.assertFalse(A.regime_of({"rows": []}, out, 0, 0.0)[0])        # with the early-abort policy on, the load half is the policy's

    def test_help_lists_the_new_flags(self):
        A = self.A
        buf = io.StringIO()
        old_argv = sys.argv
        sys.argv = ["abtest_ft2.py", "--help"]
        try:
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit):
                    A.main()
        finally:
            sys.argv = old_argv
        h = buf.getvalue()
        for flag in ("--early-abort-load", "--early-retries", "--early-max-stage", "--early-waste-s", "--early-min-window", "--early-anchor", "--no-warmup-arm"):
            self.assertIn(flag, h)


if __name__ == "__main__":
    unittest.main(verbosity=1)
