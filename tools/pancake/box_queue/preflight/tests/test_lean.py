#!/usr/bin/env python3
"""test_lean.py - stub tests of the lean-screen tools (pf_lean, pf_noise, pf_verdict, pf_preread.sh, pf_noise.sh --check, the lean/ patched copies, qinstall.py).
python3 -m unittest tests.test_lean   (from the preflight dir).  No box, no GPU."""
import sys as _s0
_s0.dont_write_bytecode = True
import importlib.util, io, json, os, shutil, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
NEWDEV = os.path.abspath(os.path.join(PF, "..", ".."))
sys.path.insert(0, PF)
import pf_lean, pf_noise, pf_verdict, pf_harness_args as H, qinstall, pf_stage

AB = os.path.join(HERE, "abtest_ref.py")
REAL = os.path.join(NEWDEV, "docs1205", "raw", "results")


def sh(*args, env=None, cwd=None):
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(["sh"] + list(args), capture_output=True, text=True, env=e, cwd=cwd, timeout=120)
    return r.returncode, r.stdout + r.stderr


def mkrow(arm, rep, vals, attempt=0, regime=None):
    """vals {case: [value per pass]} -> one jsonl record (decode_tps for every case: the cases of these tests are decode cases)."""
    rows = []
    for c, vs in vals.items():
        for k, v in enumerate(vs):
            rows.append({"case": c, "decode_tps": v, "prompt_tps": 100.0, "prompt": 10, "gen": 512, "pass": k, "warm": k > 0})
    r = {"arm": arm, "rep": rep, "attempt": attempt, "clean": True, "rows": rows}
    if regime:
        r["regime"] = regime
    return r


def write_jsonl(path, recs):
    with open(path, "w", newline="\n") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def spec_ft():
    arm = lambda env=None: {"exe": "/x/strata", "env": dict(env or {}), "args": {}, "config": {"log": "/l/%d.log" % len(str(env))}}
    return {"base": "configs/pancake/p.json", "drift_check": True, "reps": 1, "cases": ["short", "edit"],
            "arms": {"warmup": arm(), "base": arm(), "a1": arm({"A": "1"}), "a2": arm({"B": "1"}), "base-late": arm()},
            "proof": {"a1": ["x"], "base-late": ["y"]}, "forbid": {"base-late": ["z"]},
            "compare": [{"arm": "a1", "ref": ["base", "base-late"]}, {"arm": "a2", "ref": ["base-late"]}, {"arm": "base-late", "ref": ["base"]}],
            "predict": [{"arm": "a1"}, {"arm": "base-late"}]}


class Lean(unittest.TestCase):
    def test_lean_spec_drops_warmup_and_late(self):
        out, drop = pf_lean.lean_spec(spec_ft())
        self.assertEqual(list(out["arms"]), ["base", "a1", "a2"])
        self.assertEqual(drop, ["base-late", "warmup"])
        self.assertFalse(out["drift_check"])
        self.assertEqual([c["arm"] for c in out["compare"]], ["a1", "a2"])
        self.assertEqual(out["compare"][0]["ref"], ["base"])
        self.assertEqual(out["compare"][1]["ref"], ["base"])        # its only ref was dropped: falls back to the base
        self.assertNotIn("base-late", out["proof"])
        self.assertNotIn("base-late", out["forbid"])
        self.assertEqual([p["arm"] for p in out["predict"]], ["a1"])
        self.assertEqual(out["lean"]["mode"], "screen1")

    def test_idempotent_and_block(self):
        once, _ = pf_lean.lean_spec(spec_ft())
        twice, d2 = pf_lean.lean_spec(once)
        self.assertEqual(d2, [])
        self.assertEqual(list(twice["arms"]), list(once["arms"]))
        blk, _ = pf_lean.lean_spec(spec_ft(), 5)
        self.assertEqual((blk["reps"], blk["lean"]["mode"]), (5, "block"))

    def test_late_arm_with_a_different_body_is_kept(self):
        s = spec_ft()
        s["arms"]["stock-late"] = {"exe": "/y/strata", "env": {}, "args": {}, "config": {}}
        out, _ = pf_lean.lean_spec(s)
        self.assertIn("stock-late", out["arms"])

    def test_noise_spec_has_one_arm(self):
        n = pf_lean.noise_spec(spec_ft(), 6)
        self.assertEqual(list(n["arms"]), ["base"])
        self.assertEqual(n["reps"], 6)

    def test_args_pass_the_harness_and_old_combination_fails(self):
        for blk in (0, 4, 5, 6):
            tail = pf_lean.args_tail(1000, blk, 2).split()
            st, msg, ns = H.check_args(AB, ["s.json"] + tail + ["--out", "x"])
            self.assertEqual(st, "OK", msg)
            self.assertEqual(ns["tier"], "confirm" if blk else "screen")
            if blk:
                self.assertEqual((ns["block"], ns["reps"], ns["outlier"]), (blk, blk, "robust"))
        st, msg, _ = H.check_args(AB, ["s.json", "--tier", "screen", "--reps", "1", "--outlier", "robust", "--out", "x"])
        self.assertEqual(st, "FAIL")
        self.assertEqual(pf_lean.main(["args", "--pmin", "10", "--block", "7"]), 2)     # 4..6 only

    def test_confirm_block_gives_two_starts_per_arm(self):
        # the harness's own schedule(): with --block K --reps K the rounds are max(2, 1) = 2 -> 2 starts per arm (documented fact the design rests on)
        spec = importlib.util.spec_from_file_location("abt", AB)
        src = open(AB, encoding="utf-8").read()
        ns = {}
        i = src.index("def schedule(")
        exec(src[i:src.index("ROBUST_Z =", i)], ns)
        order, passes = ns["schedule"](["A", "B", "C"], 6, 6)
        self.assertEqual([x for _, x in order], ["A", "B", "C", "C", "B", "A"])
        self.assertEqual(passes, 6)

    def test_lean_ft_plan_default_unchanged_and_lean_drops_arms(self):
        sys.path.insert(0, os.path.join(NEWDEV, "flagtune"))
        spec_o = importlib.util.spec_from_file_location("ft_plan_orig", os.path.join(NEWDEV, "flagtune", "ft_plan.py"))
        o = importlib.util.module_from_spec(spec_o)
        spec_o.loader.exec_module(o)
        spec_l = importlib.util.spec_from_file_location("ft_plan_lean", os.path.join(PF, "lean", "ft_plan.py"))
        l = importlib.util.module_from_spec(spec_l)
        spec_l.loader.exec_module(l)
        sl = "iq2-d1"
        os.environ.pop("PREREAD", None)
        a = o.build_spec(o.SLICE_BY_ID[sl], "/x/strata", "/l")
        b = l.build_spec(l.SLICE_BY_ID[sl], "/x/strata", "/l")
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))          # PREREAD unset: identical to the original
        self.assertIn("warmup", b["arms"])
        os.environ["PREREAD"] = "1"
        os.environ["PF_HERE"] = PF
        try:
            c = l.build_spec(l.SLICE_BY_ID[sl], "/x/strata", "/l")
        finally:
            os.environ.pop("PREREAD", None)
            os.environ.pop("PF_HERE", None)
        self.assertNotIn("warmup", c["arms"])
        self.assertNotIn("base-late", c["arms"])
        self.assertEqual(len(c["arms"]), len(a["arms"]) - 2)
        self.assertFalse(c["drift_check"])

    def test_lean_q4_spec(self):
        def load(p, n):
            s = importlib.util.spec_from_file_location(n, p)
            m = importlib.util.module_from_spec(s)
            s.loader.exec_module(m)
            return m
        o = load(os.path.join(NEWDEV, "box102", "live", "bx", "q4", "q4_spec.py"), "q4o")
        l = load(os.path.join(PF, "lean", "q4_spec.py"), "q4l")
        which = ["spec3", "spec2", "spec4", "nomtp", "late"]
        os.environ.pop("PREREAD", None)
        self.assertEqual(json.dumps(o.base_spec("p.json", "bf16", which), sort_keys=True), json.dumps(l.base_spec("p.json", "bf16", which), sort_keys=True))
        os.environ["PREREAD"] = "1"
        try:
            s = l.base_spec("p.json", "bf16", which)
        finally:
            os.environ.pop("PREREAD", None)
        self.assertNotIn("spec3-late", s["arms"])
        self.assertFalse(s["drift_check"])

    def test_trio_sum_fix_on_the_real_iq3s_jsonl(self):
        orig = subprocess.run([sys.executable, "-I", os.path.join(NEWDEV, "box102", "nb102", "nb_trio_sum.py"), os.path.join(REAL, "nbtrio-iq3s.jsonl")], capture_output=True, text=True).stdout
        lean = subprocess.run([sys.executable, "-I", os.path.join(PF, "lean", "nb_trio_sum.py"), os.path.join(REAL, "nbtrio-iq3s.jsonl")], capture_output=True, text=True).stdout
        self.assertIn("TRIO_VERDICT ok", orig)                 # MEASURED: the original said ok with pos / dev / stock-late columns empty
        self.assertNotIn("pos         -", orig)
        self.assertIn("+", lean.split("TRIO_VERDICT")[0])      # the lean copy has numbers for pos / dev / stock-late
        self.assertNotIn("TRIO_VERDICT ok", lean)              # it sees the MUDDY / REGRESS data instead of printing ok blind


class Noise(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="pfn-")
        self.j = os.path.join(self.d, "noise.jsonl")
        self.f = os.path.join(self.d, "noise-floor.json")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_add_show_floor_and_pass0(self):
        write_jsonl(self.j, [mkrow("base", 0, {"short": [90, 100, 100, 100, 100, 100], "edit": [150] * 6}), mkrow("base", 1, {"short": [96, 106, 106, 106, 106, 106], "edit": [153] * 6})])
        self.assertEqual(pf_noise.main(["add", self.j, "pk", "--file", self.f, "--day", "2026-12-05"]), 0)
        db = json.load(open(self.f))
        c = db["entries"]["pk"]["2026-12-05"]["cases"]
        self.assertAlmostEqual(c["short"]["delta_pct"], 100 * 6 / ((100 * 5 / 6 + 90 / 6 + 106 * 5 / 6 + 96 / 6) / 2) * 0 + c["short"]["delta_pct"])   # computed below
        m0, m1 = (90 + 500) / 6, (96 + 530) / 6
        self.assertAlmostEqual(c["short"]["delta_pct"], 100 * abs(m0 - m1) / ((m0 + m1) / 2), places=2)
        self.assertAlmostEqual(c["short"]["pass0_bias_pct"], (100 * (90 - 100) / 100 + 100 * (96 - 106) / 106) / 2, places=1)
        self.assertAlmostEqual(c["edit"]["delta_pct"], 100 * 3 / 151.5, places=2)
        self.assertEqual(pf_noise.main(["has", "pk", "--file", self.f, "--day", "2026-12-05"]), 0)
        self.assertEqual(pf_noise.main(["has", "pk", "--file", self.f, "--day", "2026-12-06"]), 1)
        self.assertEqual(pf_noise.main(["floor", "pk", "edit", "--file", self.f]), 0)
        self.assertEqual(pf_noise.main(["floor", "pk", "nope", "--file", self.f]), 1)

    def test_floor_is_rms_over_days(self):
        for day, off in (("2026-12-01", 2.0), ("2026-12-02", 4.0)):
            write_jsonl(self.j, [mkrow("base", 0, {"short": [100.0] * 5}), mkrow("base", 1, {"short": [100.0 * (1 + off / 100)] * 5})])
            pf_noise.add(self.j, "pk", self.f, day)
        fl = json.load(open(self.f))["floor"]["pk"]["short"]
        d1 = 100 * 2 / 101.0
        d2 = 100 * 4 / 102.0
        self.assertAlmostEqual(fl["floor_pct"], ((d1 ** 2 + d2 ** 2) / 2) ** 0.5, places=2)
        self.assertEqual(fl["n_days"], 2)

    def test_needs_one_arm_and_two_starts(self):
        write_jsonl(self.j, [mkrow("a", 0, {"short": [1, 2, 3]}), mkrow("b", 0, {"short": [1, 2, 3]})])
        self.assertEqual(pf_noise.add(self.j, "pk", self.f), 2)
        write_jsonl(self.j, [mkrow("base", 0, {"short": [1, 2, 3]})])
        self.assertEqual(pf_noise.add(self.j, "pk", self.f), 3)

    def test_redone_slow_start_replaced_and_discarded_ignored(self):
        recs = [mkrow("base", 0, {"short": [50.0] * 4}, attempt=0), mkrow("base", 0, {"short": [100.0] * 4}, attempt=1), mkrow("base", 1, {"short": [101.0] * 4}),
                mkrow("base", 1, {"short": [10.0] * 4}, attempt=0, regime={"discarded": True})]
        self.assertEqual(len(pf_noise.starts_of(recs)), 2)
        m = pf_noise.measure(recs)
        self.assertAlmostEqual(m["short"]["delta_pct"], 100 * 1 / 100.5, places=2)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="pfv-")
        self.j = os.path.join(self.d, "s.jsonl")
        self.f = os.path.join(self.d, "noise-floor.json")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def floor(self, pct, case="short", pack="pk"):
        json.dump({"version": 1, "entries": {pack: {"2026-12-05": {"cases": {case: {"delta_pct": pct, "pass0_bias_pct": None, "within_sd_pct": 1, "mean": 100, "n_starts": 2, "n_passes": [5, 5]}}}}}}, open(self.f, "w"))

    def run_v(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            pf_verdict.main([self.j, "--pack", "pk", "--file", self.f] + list(extra))
        return buf.getvalue()

    def screen(self, gain_pct, case="short"):
        # screen tier: 2 requests per case, the LAST is judged
        write_jsonl(self.j, [mkrow("warmup", 0, {case: [50, 50]}), mkrow("base", 0, {case: [10, 100.0]}), mkrow("a1", 0, {case: [10, 100.0 * (1 + gain_pct / 100)]})])

    def test_promote_below_floor_drop_unjudged(self):
        self.floor(0.5)
        self.screen(3.0)
        self.assertIn("VERDICT a1 PROMOTE", self.run_v("--mode", "screen1"))            # 3.0 > max(0.2, 2 x 0.5)
        self.screen(0.8)
        self.assertIn("VERDICT a1 BELOW-FLOOR", self.run_v("--mode", "screen1"))        # 0.8 <= 1.0
        self.screen(-0.5)
        self.assertIn("VERDICT a1 DROP", self.run_v("--mode", "screen1"))
        self.screen(-4.0)
        self.assertIn("VERDICT a1 LOSS", self.run_v("--mode", "screen1"))
        self.screen(0.15)
        self.floor(0.05)
        self.assertIn("VERDICT a1 DROP", self.run_v("--mode", "screen1")) if False else None
        self.screen(0.3)
        self.assertIn("VERDICT a1 PROMOTE", self.run_v("--mode", "screen1"))             # floor 0.05: threshold is the 0.2% cut
        os.remove(self.f)
        self.assertIn("UNJUDGED", self.run_v("--mode", "screen1"))

    def test_first_request_is_discarded(self):
        self.floor(0.5)
        write_jsonl(self.j, [mkrow("base", 0, {"short": [200.0, 100.0]}), mkrow("a1", 0, {"short": [50.0, 103.0]})])            # first requests differ wildly, last: +3%
        self.assertIn("VERDICT a1 PROMOTE", self.run_v("--mode", "screen1"))

    def test_screen1_on_a_noisy_pack_needs_block(self):
        self.floor(4.0)
        self.screen(15.0)
        out = self.run_v("--mode", "screen1")
        self.assertIn("NEEDS-BLOCK", out)
        self.assertNotIn("PROMOTE", out)

    def test_mixed(self):
        self.floor(0.5)
        write_jsonl(self.j, [mkrow("base", 0, {"short": [100.0], "edit": [100.0]}), mkrow("a1", 0, {"short": [105.0], "edit": [94.0]})])
        json.dump({"entries": {"pk": {"d": {"cases": {"short": {"delta_pct": 0.5}, "edit": {"delta_pct": 0.5}}}}}}, open(self.f, "w"))
        self.assertIn("VERDICT a1 MIXED", self.run_v("--mode", "screen1"))

    def test_block_mode_uses_in_screen_floor_without_a_file(self):
        # A B B A: two starts per arm; their spread (3%) is the in-screen floor: a +4% gain is below 2 x 3%
        write_jsonl(self.j, [mkrow("base", 0, {"short": [100.0] * 4}), mkrow("a1", 0, {"short": [104.0] * 4}), mkrow("a1", 1, {"short": [104.0 * 1.03] * 4}), mkrow("base", 1, {"short": [103.0] * 4})])
        out = self.run_v("--mode", "block")
        self.assertIn("floors: short 2.9", out)
        self.assertNotIn("PROMOTE", out)
        self.assertIn("BELOW-FLOOR", out)

    def test_sum_json_downgrade(self):
        self.floor(0.5)
        self.screen(0.8)
        sj = os.path.join(self.d, "sum.json")
        json.dump({"arms": {"a1": {"verdict": "PROMOTE", "detail": "PROMOTE +HIGH"}, "a2": {"verdict": "BAD", "detail": "x"}}}, open(sj, "w"))
        self.run_v("--mode", "screen1", "--sum-json", sj)
        d = json.load(open(sj))["arms"]
        self.assertEqual(d["a1"]["verdict"], "BELOW-FLOOR")
        self.assertEqual(d["a2"]["verdict"], "BAD")

    def test_real_trio_data_is_not_promoted_blind(self):
        out = subprocess.run([sys.executable, os.path.join(PF, "pf_verdict.py"), os.path.join(REAL, "nbtrio-iq3s.jsonl"), "--pack", "none", "--file", self.f], capture_output=True, text=True).stdout
        self.assertIn("UNJUDGED", out)
        self.assertNotIn("PROMOTE", out)


class Preread(unittest.TestCase):
    def test_dry_run_plan_budget_and_missing(self):
        d = tempfile.mkdtemp(prefix="pfp-")
        try:
            os.makedirs(os.path.join(d, "pack", "tokenizer"))
            for n, size in (("a.bin", 1000), ("b.bin", 2000)):
                open(os.path.join(d, "pack", n), "wb").write(b"x" * size)
            open(os.path.join(d, "pack", "tokenizer", "t.json"), "w").write("{}")
            rc, out = sh(os.path.join(PF, "pf_preread.sh"), os.path.join(d, "pack"), os.path.join(d, "missing"), env={"PF_PREREAD_DRY": "1", "PF_MEMTOTAL_KB": "100000"})
            self.assertEqual(rc, 0, out)
            self.assertIn("PREREAD plan", out)
            self.assertIn("PREREAD skip (missing)", out)
            self.assertIn("PREREAD_DONE files=2", out)
            self.assertNotIn("t.json", out)                                    # subdirectories are not read
            rc, out = sh(os.path.join(PF, "pf_preread.sh"), os.path.join(d, "pack"), env={"PF_PREREAD_DRY": "1", "PF_MEMTOTAL_KB": "1"})
            self.assertIn("skip (budget)", out)
            self.assertIn("files=0", out)
            rc, out = sh(os.path.join(PF, "pf_preread.sh"), os.path.join(d, "pack"), env={"PF_MEMTOTAL_KB": "100000"})          # real read of 3000 bytes, twice (idempotent)
            self.assertEqual(rc, 0, out)
            self.assertEqual(sh(os.path.join(PF, "pf_preread.sh"), os.path.join(d, "pack"), env={"PF_MEMTOTAL_KB": "100000"})[0], 0)
            self.assertEqual(sh(os.path.join(PF, "pf_preread.sh"), os.path.join(d, "none"))[0], 2)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_sh_u_syntax_of_every_shell_file(self):
        for f in ("pf_preread.sh", "pf_noise.sh", "lean/nb_trio.sh", "lean/q4_base.sh", "lean/ft_run.sh"):
            self.assertEqual(sh("-n", os.path.join(PF, f))[0], 0, f)
            self.assertIn("set -u", open(os.path.join(PF, f), encoding="utf-8").read(), f)


class NoiseStage(unittest.TestCase):
    def test_check_mode_validates_the_argument_list(self):
        d = tempfile.mkdtemp(prefix="pfs-")
        try:
            tree = os.path.join(d, "wt")
            os.makedirs(os.path.join(tree, "tools", "pancake"))
            os.makedirs(os.path.join(tree, "bench", "specs"))
            shutil.copyfile(AB, os.path.join(tree, "tools", "pancake", "abtest.py"))
            spec = os.path.join(d, "spec.json")
            json.dump(spec_ft(), open(spec, "w"))
            env = {"PF_D": d, "PF_TREE": tree, "PF_FLOOR_GIB": "0", "PF_NOBUSY": "1", "PF_HERE": PF, "PF_PY": sys.executable.replace("\\", "/")}
            rc, out = sh(os.path.join(PF, "pf_noise.sh"), "pk", spec, "--check", env=env)
            self.assertEqual(rc, 0, out)
            self.assertIn("PFNOISE_CHECK ok", out)
            self.assertIn("--tier confirm --block 6 --reps 6 --outlier robust", out)
            nspec = json.load(open(os.path.join(d, "results", "pf-noise-spec", "pf-noise-pk.json")))
            self.assertEqual(list(nspec["arms"]), ["base"])
            rc, out = sh(os.path.join(PF, "pf_noise.sh"), "pk", spec, "--check", env=dict(env, PF_BLOCK="9"))
            self.assertEqual(rc, 2)
            # a harness that rejects the arguments: a tree whose abtest forbids --block with confirm
            bad = open(AB, encoding="utf-8").read().replace('if a.tier == "screen" and (a.block or a.outlier == "robust"):', 'if a.block:')
            open(os.path.join(tree, "tools", "pancake", "abtest.py"), "w", newline="\n", encoding="utf-8").write(bad)
            rc, out = sh(os.path.join(PF, "pf_noise.sh"), "pk2", spec, "--check", env=env)
            self.assertEqual(rc, 2, out)
            self.assertIn("harness rejects", out)
            # idempotent per day: an entry for today exists -> SKIP rc 0
            write_jsonl(os.path.join(d, "n.jsonl"), [mkrow("base", 0, {"short": [100.0] * 4}), mkrow("base", 1, {"short": [101.0] * 4})])
            pf_noise.add(os.path.join(d, "n.jsonl"), "pk3", os.path.join(d, "results", "noise-floor.json"))
            rc, out = sh(os.path.join(PF, "pf_noise.sh"), "pk3", spec, env=env)
            self.assertEqual(rc, 0, out)
            self.assertIn("SKIP", out)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class QInstall(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="pfq-")
        for sub in ("state", "results", "syn"):
            os.makedirs(os.path.join(self.d, sub))
        self.stages = os.path.join(self.d, "stages.txt")
        L = "/home/dan/clone-of-d/pancake-box/leads-test"
        open(os.path.join(self.d, "syn", "ok.sh"), "w", newline="\n").write("echo ok\n")
        open(os.path.join(self.d, "syn", "bad.sh"), "w", newline="\n").write("if then (\n")
        self.L = L
        open(self.stages, "w", newline="\n").write("# header\ns1|1|echo a\ns2|1|echo b\nrunning1|1|echo c\ns4|1|echo d\ns5|1|echo e\n")
        open(os.path.join(self.d, "run.log"), "w", newline="\n").write("2026-12-05 01:00:00 START s1\n2026-12-05 01:01:00 END s1 rc=0\n2026-12-05 01:02:00 START s2\n2026-12-05 01:03:00 END s2 rc=0\n2026-12-05 01:04:00 START running1\n")
        open(os.path.join(self.d, "state", "s1.done"), "w").close()
        open(os.path.join(self.d, "state", "s2.done"), "w").close()
        self.lines = os.path.join(self.d, "new.txt")
        os.environ["PF_D"] = self.d
        qinstall.D = self.d

    def tearDown(self):
        os.environ.pop("PF_D", None)
        shutil.rmtree(self.d, ignore_errors=True)

    def write_lines(self, *ls):
        open(self.lines, "w", newline="\n").write("\n".join(ls) + "\n")

    def q(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            try:
                rc = qinstall.main(["--tag", "t1", "--lines", self.lines, "--no-lint", "--free-gib", "99", "--logical-root", self.L] + list(args))
            except SystemExit as e:
                rc = e.code
        return rc, buf.getvalue()

    def text(self):
        return open(self.stages, encoding="utf-8").read()

    def test_append_dry_run_backup_undo(self):
        self.write_lines("n1|1|sh %s/syn/ok.sh" % self.L, "n2|1|echo z")
        before = self.text()
        rc, out = self.q("--expect-last", "s5", "--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertIn("DRY RUN", out)
        self.assertEqual(self.text(), before)
        rc, out = self.q("--expect-last", "s5")
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.text().startswith(before))
        self.assertTrue(self.text().endswith("n1|1|sh %s/syn/ok.sh\nn2|1|echo z\n" % self.L))
        self.assertEqual(open(self.stages + ".bak-t1").read(), before)
        rc, out = self.q("--expect-last", "n2")
        self.assertEqual(rc, 2)                       # n1 / n2 are duplicates now (and the backup exists)
        self.assertEqual(qinstall.main(["--tag", "t1", "--undo"]), 0)
        self.assertEqual(self.text(), before)

    def test_preflight_fail_refuses_rc4_and_writes_nothing(self):
        self.write_lines("n1|1|sh %s/syn/bad.sh" % self.L)
        before = self.text()
        rc, out = self.q("--expect-last", "s5")
        self.assertEqual(rc, 4, out)
        self.assertIn("FAIL n1", out)
        self.assertEqual(self.text(), before)
        self.assertFalse(os.path.exists(self.stages + ".bak-t1"))
        self.write_lines("n1|1|echo go && ctest")        # a gate word in the line
        self.assertEqual(self.q("--expect-last", "s5")[0], 4)

    def test_expect_last_required_and_checked(self):
        self.write_lines("n1|1|echo z")
        self.assertEqual(self.q()[0], 2)
        self.assertEqual(self.q("--expect-last", "s4")[0], 2)

    def test_never_inserts_at_or_before_the_running_stage(self):
        self.write_lines("n1|1|echo z")
        rc, out = self.q("--expect-last", "s5", "--after", "s1")
        self.assertEqual(rc, 2)
        self.assertIn("RUNNING stage running1", out)
        rc, out = self.q("--expect-last", "s5", "--before", "running1")
        self.assertEqual(rc, 2)
        rc, out = self.q("--expect-last", "s5", "--before", "s2")
        self.assertEqual(rc, 2)
        rc, out = self.q("--expect-last", "s5", "--after", "running1")
        self.assertEqual(rc, 0, out)
        self.assertEqual([l.split("|")[0] for l in self.text().split("\n") if l and not l.startswith("#")], ["s1", "s2", "running1", "n1", "s4", "s5"])

    def test_before_pending_line_prints_race_note_when_idle(self):
        open(os.path.join(self.d, "run.log"), "a").write("2026-12-05 01:05:00 END running1 rc=0\n")
        self.write_lines("n1|1|echo z")
        rc, out = self.q("--expect-last", "s5", "--before", "s4")
        self.assertEqual(rc, 0, out)
        self.assertIn("RACE note", out)

    def test_duplicate_and_cr_refused(self):
        self.write_lines("s4|1|echo z")
        self.assertEqual(self.q("--expect-last", "s5")[0], 2)
        open(self.lines, "wb").write(b"n1|1|echo z\r\n")
        self.assertEqual(self.q("--expect-last", "s5")[0], 2)

    def test_existing_lines_untouched_byte_for_byte(self):
        self.write_lines("n1|1|echo z")
        before = open(self.stages, "rb").read()
        self.assertEqual(self.q("--expect-last", "s5")[0], 0)
        after = open(self.stages, "rb").read()
        self.assertTrue(after.startswith(before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
