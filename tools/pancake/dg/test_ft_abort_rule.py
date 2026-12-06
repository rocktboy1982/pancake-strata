#!/usr/bin/env python3
"""Tests of ft_abort_rule.py and of the early-abort path of abtest_ft3.py (made by make_driver_v2.py).  The FIXTURE is the real stage ftval2 (results/ftval1.*, 2026-12-06 13:03-13:25): testdata/ftval1/.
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
FX3 = os.path.join(HERE, "testdata", "ftval3")
OLD_ABORT_RATES = [0.67, 0.39, 0.45, 0.65, 0.44, 0.41, 0.43]


def fx(name):
    return open(os.path.join(FX, name), encoding="utf-8", errors="replace").read()


def flow(rates, arms, policy):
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
                break
        out.append((arm, seq))
    return out


def fx3(name):
    return open(os.path.join(FX3, name), encoding="utf-8", errors="replace").read()


G = 33.02   # GiB of the IQ2_XS pack: a load at 0.45 GiB/s lasts 73 s, at 0.95 GiB/s 35 s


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
        sf = F.START_FAILED.findall(so)
        self.assertEqual(len(sf), 7)
        self.assertTrue(all("slow load: early abort" in e for _, e in sf))
        self.assertEqual(len(re.findall(r"^EARLY-REDO ", so, re.M)), 6)   # the 4th abort of base-late hit the redo cap: its slot was lost

    def test_saved_start_table_agrees(self):
        tab = json.load(open(os.path.join(FX, "starts.json")))
        st = F.starts_of(fx("ftval1.stdout"))
        self.assertEqual([(t["rate"], t["outcome"], t["arm"]) for t in tab], [(s["rate"], s["outcome"], s["arm"]) for s in st])
        for t in tab:
            self.assertTrue(t["rate"] < 0.8 if t["outcome"] == "early-abort" else t["rate"] >= 0.95)

    # ---- the decision function, one row per rule: (name, kwargs of AbortPolicy, prior calls [(slot, arm, rate, gib)], the call, expected action, words of the reason)
    TABLE = [
        ("healthy rate at the limit", {}, [], ("s", "vexp", 0.8, G), F.KEEP, "healthy"),
        ("healthy rate above", {}, [], ("s", "base", 1.07, G), F.KEEP, "healthy"),
        ("rule off", {"rate": 0}, [], ("s", "base", 0.1, G), F.KEEP, "healthy"),
        ("unknown rate", {}, [], ("s", "base", None, G), F.KEEP, "healthy"),
        ("window: a 10 s load is not judged", {}, [], ("s", "vexp", 0.5, 5.0), F.KEEP, "observation window"),
        ("window: also for an anchor", {}, [], ("s", "base", 0.5, 5.0), F.KEEP, "observation window"),
        ("unknown pack size: judged", {}, [], ("s", "vexp", 0.5, None), F.ABORT, "slow load"),
        ("other arm, first slow start: abort", {}, [], ("s", "vexp", 0.5, G), F.ABORT, "confirmed slow"),
        ("other arm, redo of the same slot: kept", {}, [("s", "vexp", 0.5, G)], ("s", "vexp", 0.5, G), F.KEEP_SLOW, "redo cap 1"),
        ("other arm, another slot: abort", {}, [("s", "vexp", 0.5, G)], ("t", "vexp", 0.5, G), F.ABORT, "confirmed slow"),
        ("anchor base, 1st slow start: redo", {}, [], ("s", "base", 0.45, G), F.ABORT, "confirmed slow"),
        ("anchor base, 2nd slow start: redo", {}, [("s", "base", 0.45, G)], ("s", "base", 0.44, G), F.ABORT, "confirmed slow"),
        ("anchor base, 3rd slow start: kept and flagged", {}, [("s", "base", 0.45, G), ("s", "base", 0.44, G)], ("s", "base", 0.43, G), F.KEEP_SLOW, "redo cap 2"),
        ("anchor base-late by name", {}, [], ("s", "base-late", 0.45, G), F.ABORT, "confirmed slow"),
        ("anchor warmup by name", {}, [], ("s", "warmup", 0.45, G), F.ABORT, "confirmed slow"),
        ("anchor named by the caller", {"anchors": ("ecap-ref",)}, [("s", "ecap-ref", 0.45, G)], ("s", "ecap-ref", 0.44, G), F.ABORT, "confirmed slow"),
        ("same arm not named: one redo only", {}, [("s", "ecap-ref", 0.45, G)], ("s", "ecap-ref", 0.44, G), F.KEEP_SLOW, "redo cap 1"),
        ("anchor redos 0: first slow anchor start is kept", {"anchor_redos": 0}, [], ("s", "base", 0.45, G), F.KEEP_SLOW, "redo cap 0"),
        ("run abort budget", {"max_stage": 2}, [("a", "vexp", 0.5, G), ("b", "gx", 0.5, G)], ("c", "gy", 0.5, G), F.KEEP_SLOW, "abort budget 2"),
        ("run abort budget also holds for an anchor", {"max_stage": 1}, [("a", "vexp", 0.5, G)], ("b", "base", 0.5, G), F.KEEP_SLOW, "abort budget 1"),
        ("time budget: 66 s + 66 s > 100 s", {"max_waste_s": 100}, [("a", "gx", 0.5, G)], ("b", "gy", 0.5, G), F.KEEP_SLOW, "time budget"),
        ("time budget exactly met passes", {"max_waste_s": 132.08}, [("a", "gx", 0.5, G)], ("b", "gy", 0.5, G), F.ABORT, "confirmed slow"),
    ]

    def test_decision_table(self):
        for name, kw, prior, call, want, word in self.TABLE:
            p = F.AbortPolicy(**kw)
            for c in prior:
                self.assertEqual(p.decide(*c).action, F.ABORT, name + " (prior call must abort)")
            d = p.decide(*call)
            self.assertEqual(d.action, want, "%s: %s" % (name, d))
            self.assertIn(word, d.reason, name)

    def test_defaults_and_the_numbers(self):
        p = F.AbortPolicy()
        self.assertEqual((p.rate, p.max_slot, p.anchor_redos, p.max_stage, p.max_waste_s, p.min_window_s, p.max_redos), (0.8, 1, 2, 8, 900.0, 20.0, 2))
        # the worst case is the run budget: 3 anchor slots x 2 redos + 2 other aborts = 8 aborts of ~110 s (the longest measured load) = 880 s <= 900 s
        self.assertLessEqual(8 * 110, p.max_waste_s)
        self.assertEqual(3 * p.anchor_redos + 2 * p.max_slot, p.max_stage)
        # and the budget is really enforced: 8 aborts of 110 s fit, a 9th is kept
        q = F.AbortPolicy()
        for i in range(8):
            self.assertEqual(q.decide("s%d" % i, "gx%d" % i, 0.3, 33.0)[0], F.ABORT)      # 110 s each
        self.assertEqual(q.decide("s9", "gx9", 0.3, 33.0)[0], F.KEEP_SLOW)
        self.assertAlmostEqual(q.waste_s, 880.0)

    def test_old_rule_reproduces_the_seven_aborts_and_the_lost_slot(self):
        old = F.AbortPolicy(rate=0.8, max_slot=99, anchor_redos=99, max_stage=99, max_waste_s=1e12, min_window_s=0)
        res = flow([s["rate"] for s in F.starts_of(fx("ftval1.stdout"))], ["base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late", "base-late"], old)
        self.assertEqual(sum(1 for _, seq in res for _, a in seq if a == F.ABORT), 7)

    def test_replay_real_ftval1_rates_with_the_redo_policy(self):
        rates = [s["rate"] for s in F.starts_of(fx("ftval1.stdout"))]
        arms = ["base", "ecap-ref", "ecap-ctx8k", "vexp", "base-late", "base-late"]
        p = F.AbortPolicy(anchors=("ecap-ref",))
        res = flow(rates, arms, p)
        for arm, seq in res:
            self.assertNotEqual(seq[-1][1], F.ABORT, "slot of %s ended on an abort: slot lost" % arm)
            self.assertLessEqual(sum(1 for _, a in seq if a == F.ABORT), 2 if F.is_anchor(arm, ("ecap-ref",)) else 1)
        # ecap-ref (anchor): .67 abort, .39 abort, .45 kept and flagged (3 tries, all slow); the rest see healthy loads
        self.assertEqual(res[1][1], [(0.67, F.ABORT), (0.39, F.ABORT), (0.45, F.KEEP_SLOW)])
        self.assertEqual(res[5][1], [(0.65, F.ABORT), (0.44, F.ABORT), (0.41, F.KEEP_SLOW)])   # the second base-late slot of that stage met the 4-start slow run
        self.assertEqual([x[1][0][1] for x in res[2:5]], [F.KEEP] * 3)
        self.assertEqual(p.slow_anchor, ["ecap-ref", "base-late"])
        self.assertEqual((p.aborts, round(p.waste_s)), (4, round(G / 0.67 + G / 0.39 + G / 0.65 + G / 0.44)))   # 49 + 85 + 51 + 75 = 260 s, was 777 s
        self.assertLess(p.waste_s, p.max_waste_s)

    def test_replay_real_ftval3_the_slow_kept_anchor_is_now_redone(self):
        """ftval3 (2026-12-07): the 2-start slow run of ecap-ref (0.48) and base-late (0.44, 0.43) with the old floor KEPT 0.48 and 0.44 (ecap-ref MUDDY); now:"""
        st = F.starts_of(fx3("ftval3.stdout"))
        self.assertEqual([(s["arm"], s["rate"]) for s in st[:4]], [("base", 1.0), ("ecap-ref", 0.48), ("base-late", 0.44), ("base-late", 0.43)])
        self.assertEqual(st[4]["rate"], 0.95)       # the start the 660 s cap cut: the load before the cap was fast
        p = F.AbortPolicy(anchors=("ecap-ref",))
        seq = [("base", "base", 1.0), ("ecap-ref", "ecap-ref", 0.48), ("base-late", "base-late", 0.44), ("base-late", "base-late", 0.43), ("base-late", "base-late", 0.95)]
        got = [(slot, rate, p.decide(slot, arm, rate, G)[0]) for slot, arm, rate in seq]
        self.assertEqual(got, [("base", 1.0, F.KEEP), ("ecap-ref", 0.48, F.ABORT), ("base-late", 0.44, F.ABORT), ("base-late", 0.43, F.ABORT), ("base-late", 0.95, F.KEEP)])
        self.assertEqual(p.slow_anchor, [])        # no slow anchor start is kept: the 0.95 start measures base-late, ecap-ref is redone first
        self.assertEqual((p.aborts, round(p.waste_s)), (3, round(G / 0.48 + G / 0.44 + G / 0.43)))   # 69 + 75 + 77 = 220 s of NOT-MEASURED loads
        # the same slow run lasting longer (every try of ecap-ref slow): the 3rd is kept, flagged, and the verdict layer calls it INCONCLUSIVE-REGIME
        q = F.AbortPolicy(anchors=("ecap-ref",))
        acts = [q.decide("ecap-ref", "ecap-ref", r, G)[0] for r in (0.48, 0.44, 0.43)]
        self.assertEqual(acts, [F.ABORT, F.ABORT, F.KEEP_SLOW])
        self.assertEqual(q.slow_anchor, ["ecap-ref"])
        self.assertIn("slow_anchor=ecap-ref", q.report())

    def test_healthy_starts_are_never_aborted(self):
        p = F.AbortPolicy(rate=0.8)
        for r in (0.8, 0.81, 0.92, 0.95, 0.96, 1.01, 1.07, 1.14):
            self.assertEqual(p.decide(("s", r), "vexp", r, G)[0], F.KEEP)
        self.assertEqual(p.aborts, 0)

    def test_parse_load(self):
        self.assertEqual(F.parse_load("x\nloaded 33.02 GiB at 0.41 GiB/s\nloaded 2.00 GiB at 1.10 GiB/s"), (2.0, 1.10))
        self.assertEqual(F.parse_load("nothing"), (None, None))

    # ---- the box-state gate
    GATE = [
        ("two fast loads open it", dict(n=2), [(1.0, 0), (0.95, 100)], [F.WAIT, F.GO]),
        ("a slow load resets the run", dict(n=2), [(1.0, 0), (0.5, 100), (0.9, 200), (0.95, 300)], [F.WAIT, F.WAIT, F.WAIT, F.GO]),
        ("a failed probe counts as slow", dict(n=1), [(None, 0), (0.9, 100)], [F.WAIT, F.GO]),
        ("timeout: go on flagged", dict(n=2, max_wait_s=300), [(0.5, 100), (0.5, 200), (0.5, 300)], [F.WAIT, F.WAIT, F.GIVE_UP]),
        ("the last allowed probe may still open it", dict(n=1, max_wait_s=300), [(0.5, 100), (0.9, 300)], [F.WAIT, F.GO]),
        ("rate exactly at the limit is fast", dict(n=1, rate=0.8), [(0.8, 0)], [F.GO]),
    ]

    def test_gate_table(self):
        for name, kw, feeds, want in self.GATE:
            g = F.FastLoadGate(**kw)
            self.assertEqual([g.feed(r, t).action for r, t in feeds], want, name)


def load_driver():
    if not hasattr(os, "sysconf"):
        os.sysconf = lambda name: 100
        os.sysconf_names = {"SC_CLK_TCK": 2}
    sys.modules.setdefault("ft_abort_rule3", F)   # the driver imports the policy under its box file name ft_abort_rule3 (the repo file is ft_abort_rule.py)
    path = os.path.join(HERE, "abtest_ft3.py")
    spec = importlib.util.spec_from_file_location("abtest_ft3", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["abtest_ft3"] = mod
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
        A.set_policy(rate=0.8, max_slot=1, anchor_redos=2, max_stage=8, max_waste_s=900, min_window_s=20, anchors=("ecap-ref",))
        A.EARLY["retries"] = A.POLICY.max_redos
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
        # ecap-ref (anchor) of ftval2: .67, .39 are aborted (NOT MEASURED, engine stopped), the third try (.45) is KEPT and flagged
        for i, (rate, want) in enumerate(((tab[1]["rate"], "EARLY-ABORT"), (tab[2]["rate"], "EARLY-ABORT"), (tab[3]["rate"], "SLOW-KEPT"))):
            ab, lines = self.start((0, "ecap-ref", 1), "ecap-ref", rate)
            self.assertEqual(ab, want == "EARLY-ABORT", i)
            self.assertTrue(lines[0].startswith(want + " ecap-ref"), lines)
            if ab:
                self.assertIn("NOT MEASURED", lines[0])
        self.assertEqual(self.stopped, [1, 1])
        self.assertEqual(A.EARLY["slow_rate"], 0.45)
        # ctx8k is no anchor: aborted once, the redo of the same slot is kept
        ab, lines = self.start((0, "ecap-ctx8k", 2), "ecap-ctx8k", 0.5)
        self.assertTrue(ab)
        ab, lines = self.start((0, "ecap-ctx8k", 2), "ecap-ctx8k", 0.5)
        self.assertFalse(ab)
        self.assertIn("redo cap 1", lines[0])
        ab, lines = self.start((0, "vexp", 3), "vexp", tab[6]["rate"])
        self.assertFalse(ab)
        self.assertEqual(lines, [])
        self.assertNotIn("slow_rate", A.EARLY)   # a healthy start carries no flag
        self.assertEqual(A.EARLY["aborts"], 3)
        self.assertIn("EARLY-REPORT aborts=3", A.POLICY.report())
        self.assertEqual(A.POLICY.slow_anchor, ["ecap-ref"])

    def test_box_gate_probes_until_n_fast_loads(self):
        A = self.A
        import types
        rates = iter([0.5, 0.9, 0.95])
        calls, t = [], [0.0]

        def fake_start(cfg_path, log_out, port, ready_wait=None):
            calls.append(log_out)
            t[0] += 100.0   # one probe = one 100 s load
            r = next(rates)
            self.log.append("strata generate: loaded 33.02 GiB at %g GiB/s" % r)   # the engine log is appended to
            return object(), None
        A.start_server, A.make_config, A.EARLY["pause"] = fake_start, (lambda base, arm, path: {"log": "x"}), 0.0
        a = types.SimpleNamespace(gate_fast_loads=2, gate_max_wait_min=15.0, port=1)
        say = Say()
        d = A.box_gate(a, {"arms": {"base": {}}}, "b", __import__("pathlib").Path("/w"), "base", say, clock=lambda: t[0], nap=lambda s: None)
        self.assertEqual(d.action, F.GO)
        self.assertEqual(len(calls), 3)   # slow, fast, fast
        self.assertTrue(say.lines[-1].startswith("GATE-OPEN after") and not A.EARLY["gate_timeout"])
        self.assertEqual([l.split(":")[0] for l in say.lines[:3]], ["GATE-PROBE 1", "GATE-PROBE 2", "GATE-PROBE 3"])
        # a box that stays slow: the gate gives up after the maximum wait and the run goes on flagged
        A.EARLY["gate_timeout"] = None
        rates = iter([0.4] * 20)
        a.gate_max_wait_min = 5.0
        say = Say()
        t[0] = 0.0
        d = A.box_gate(a, {"arms": {"base": {}}}, "b", __import__("pathlib").Path("/w"), "base", say, clock=lambda: t[0], nap=lambda s: None)
        self.assertEqual(d.action, F.GIVE_UP)
        self.assertTrue(say.lines[-1].startswith("GATE-TIMEOUT") and A.EARLY["gate_timeout"])

    def test_off_means_off(self):
        self.A.EARLY["rate"] = 0.0
        ab, lines = self.start("s", "ecap-ctx8k", 0.3)
        self.assertEqual((ab, lines), (False, []))

    def test_source_prints_not_measured_and_reports(self):
        src = open(os.path.join(HERE, "abtest_ft3.py"), encoding="utf-8").read()
        self.assertEqual(len(re.findall(r'NOT-MEASURED \{(?:sid|arm)\} \{err\}" if "early abort" in err else f"START-FAILED', src)), 2)
        self.assertIn("EARLY-FAIL: no record for arm(s)", src)
        self.assertIn('return 2 if EARLY.get("fail") else None', src)
        self.assertIn('rec["slow_load"] = EARLY["slow_rate"]', src)
        self.assertIn('default=1, help="with --early-abort-load: aborts (then redos) per start slot', src)

    def test_canary_load_half_is_delegated_to_the_policy(self):
        src = open(os.path.join(HERE, "abtest_ft3.py"), encoding="utf-8").read()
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
        sys.argv = ["abtest_ft3.py", "--help"]
        try:
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit):
                    A.main()
        finally:
            sys.argv = old_argv
        h = buf.getvalue()
        for flag in ("--early-abort-load", "--early-retries", "--early-max-stage", "--early-waste-s", "--early-min-window", "--early-anchor", "--early-anchor-redos", "--gate-fast-loads", "--gate-max-wait-min", "--no-warmup-arm"):
            self.assertIn(flag, h)


if __name__ == "__main__":
    unittest.main(verbosity=1)
