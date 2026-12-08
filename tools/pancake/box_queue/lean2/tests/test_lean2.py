#!/usr/bin/env python3
"""test_lean2.py - stub tests of the lean2 package (PC; no box, no GPU, no engine).
Run:  cd lean2 && python -W ignore -m unittest tests.test_lean2        (about 3-6 min: the install tests run pf_stage over a copy of the live queue)
Covers: default-unchanged proofs (patched files == originals' output without PREREAD), pf_seed, pf_verdict flags, s1_spec / s1_sum / kn_spec lean paths on the REAL old jsonl,
screen_lean.sh with a fake abtest (screen1 and block), kn_run.sh / trn_run.sh dry runs (spec cut + guards), s1_run.sh --check, install_lean2.py (dry run, install, undo, refusals)."""
import sys as _s0
_s0.dont_write_bytecode = True
import hashlib, json, os, shutil, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
L2 = os.path.dirname(HERE)
SP = os.path.dirname(L2)                       # speedup
PFSRC = os.path.join(SP, "preflight")
MIRROR = os.path.join(SP, "install", "mirror")
NEWDEV = os.path.dirname(SP)
REAL = os.path.join(NEWDEV, "docs1205", "raw", "results")
ORIG = os.path.join(L2, "orig")
ROOT = "/home/dan/clone-of-d/pancake-box/leads-test"
AB = os.path.join(PFSRC, "tests", "abtest_ref.py")
sys.path.insert(0, os.path.join(L2, "pf"))
sys.path.insert(0, PFSRC)
PFMERGED = os.path.join(tempfile.mkdtemp(prefix="l2pf-"), "pf")        # the box's $D/pf as it will look after the install: installed pf tools + the lean2 files over them
os.makedirs(PFMERGED)
for _f in os.listdir(PFSRC):
    if _f.startswith("pf_") and os.path.isfile(os.path.join(PFSRC, _f)):
        shutil.copy(os.path.join(PFSRC, _f), PFMERGED)
for _f in os.listdir(os.path.join(L2, "pf")):
    if os.path.isfile(os.path.join(L2, "pf", _f)):
        shutil.copy(os.path.join(L2, "pf", _f), PFMERGED)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def run(args, env=None, cwd=None, timeout=300):
    e = dict(os.environ)
    e.update(env or {})
    r = subprocess.run(args, capture_output=True, text=True, env=e, cwd=cwd, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def py(*a, **k):
    return run([sys.executable, "-I"] + list(a), **k)


def wjson(p, o):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", newline="\n") as f:
        json.dump(o, f, indent=1)


def lean_like(src, dst):
    """the real old s1q36fl.jsonl without its warmup and late rows = what a lean screen1 writes"""
    rows = [json.loads(l) for l in open(src) if l.strip()]
    with open(dst, "w", newline="\n") as f:
        for r in rows:
            if r["arm"] not in ("warmup", "base-late"):
                f.write(json.dumps(r) + "\n")


class Data(unittest.TestCase):
    """default-unchanged proofs and the python tools"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="l2d-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    # ---- default behaviour is unchanged
    def test_pf_verdict_default_unchanged(self):
        j = os.path.join(REAL, "nbtrio-iq3s.jsonl")
        a = py(os.path.join(PFSRC, "pf_verdict.py"), j, "--pack", "none", "--file", os.path.join(self.tmp, "none.json"))
        b = py(os.path.join(PFMERGED, "pf_verdict.py"), j, "--pack", "none", "--file", os.path.join(self.tmp, "none.json"))
        self.assertEqual(a, b)

    def test_s1_sum_default_unchanged(self):
        d = os.path.join(self.tmp, "w")
        os.makedirs(d, exist_ok=True)
        cfg = os.path.join(MIRROR, "s1", "cfg", "s1q36fl.json")
        sp = os.path.join(MIRROR, "s1", "specs", "1600-s1-q36-flags.json")
        o1, o2 = os.path.join(self.tmp, "o1.txt"), os.path.join(self.tmp, "o2.txt")
        a = py(os.path.join(ORIG, "s1_s1_sum.py"), os.path.join(REAL, "s1q36fl.jsonl"), d, cfg, o1, sp)
        b = py(os.path.join(L2, "s1", "s1_sum.py"), os.path.join(REAL, "s1q36fl.jsonl"), d, cfg, o2, sp)
        self.assertEqual(a, b)
        self.assertEqual(open(o1).read(), open(o2).read())

    def test_kn_spec_default_unchanged(self):
        src = os.path.join(MIRROR, "kn", "1700-kn-screen.json")
        exe = json.load(open(src))["arms"]["ref"]["exe"]
        o1, o2 = os.path.join(self.tmp, "k1.json"), os.path.join(self.tmp, "k2.json")
        names = "ref,t192,rq,rq-unr8"
        a = py(os.path.join(ORIG, "kn_kn_spec.py"), "cut", src, o1, names, exe, "1")
        b = py(os.path.join(L2, "kn", "kn_spec.py"), "cut", src, o2, names, exe, "1")
        self.assertEqual(a[0], 0, a)
        self.assertEqual(a[1].replace(o1, "X"), b[1].replace(o2, "X"))
        self.assertEqual(open(o1).read(), open(o2).read())
        self.assertEqual(list(json.load(open(o1))["arms"]), ["warmup", "ref", "t192", "rq", "rq-unr8"])

    def test_kn_spec_lean(self):
        src = os.path.join(MIRROR, "kn", "1700-kn-screen.json")
        exe = json.load(open(src))["arms"]["ref"]["exe"]
        o = os.path.join(self.tmp, "k3.json")
        rc, out = py(os.path.join(L2, "kn", "kn_spec.py"), "cut", src, o, "warmup,ref,t192,t256,rq,rq-unr8,rq-unr4,ref-late", exe, "1", "", "--lean")
        self.assertEqual(rc, 0, out)
        s = json.load(open(o))
        self.assertEqual(list(s["arms"]), ["ref", "t192", "t256", "rq", "rq-unr8", "rq-unr4"])
        self.assertIs(s["drift_check"], False)
        self.assertNotIn("warmup", s["proof"])

    # ---- pf_seed
    def test_seed_values_and_layout(self):
        import pf_seed, pf_noise
        f = os.path.join(self.tmp, "nf.json")
        rc, out = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "s1q36fl.jsonl"), "s1-q36q4", "--arms", "warmup,base,base-late", "--all-attempts", "--file", f)
        self.assertEqual(rc, 0, out)
        db = pf_noise.load(f)
        fl = pf_noise.floors(db, "s1-q36q4")
        self.assertAlmostEqual(fl["long64k"]["floor_pct"], 0.15, delta=0.02)
        self.assertAlmostEqual(fl["longdec32k"]["floor_pct"], 2.96, delta=0.05)
        self.assertAlmostEqual(fl["short"]["floor_pct"], 0.39, delta=0.03)
        self.assertTrue(db["entries"]["s1-q36q4"][list(db["entries"]["s1-q36q4"])[0]]["seeded"])
        # idempotent for a seeded day, refused over a real entry
        rc2, _ = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "s1q36fl.jsonl"), "s1-q36q4", "--arms", "warmup,base,base-late", "--all-attempts", "--file", f)
        self.assertEqual(rc2, 0)
        day = list(db["entries"]["s1-q36q4"])[0]
        db["entries"]["s1-q36q4"][day].pop("seeded")
        json.dump(db, open(f, "w"))
        rc3, out3 = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "s1q36fl.jsonl"), "s1-q36q4", "--arms", "warmup,base,base-late", "--all-attempts", "--file", f)
        self.assertEqual(rc3, 3, out3)

    def test_seed_ornith_all_slow_starts(self):
        f = os.path.join(self.tmp, "nf2.json")
        rc, out = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "q36pf-scr-orn.jsonl"), "ft-q36orn", "--arms", "warmup,orn-def", "--include-discarded", "--all-attempts", "--file", f)
        self.assertEqual(rc, 0, out)
        self.assertIn("n 4 values", out)
        import pf_noise
        fl = pf_noise.floors(pf_noise.load(f), "ft-q36orn")
        self.assertEqual(sorted(fl), ["long64k", "short"])
        # without --include-discarded three of the four starts are regime-discarded: one start is left -> refused
        rc2, out2 = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "q36pf-scr-orn.jsonl"), "x", "--arms", "warmup,orn-def", "--file", os.path.join(self.tmp, "nf3.json"))
        self.assertEqual(rc2, 2, out2)
        rc3, out3 = py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(self.tmp, "nope.jsonl"), "x", "--arms", "a", "--file", os.path.join(self.tmp, "nf4.json"))
        self.assertEqual(rc3, 2, out3)

    # ---- pf_verdict flags on the real old run (lean-like rows)
    def _verdict(self, *extra):
        j = os.path.join(self.tmp, "lean.jsonl")
        lean_like(os.path.join(REAL, "s1q36fl.jsonl"), j)
        rows = [json.loads(l) for l in open(j)]
        for r in rows:                                   # the REAL fa start has a last short request 5.7% under base (a real -3% guard hit: MIXED); make it neutral for the scope test
            if r["arm"] == "fa":
                for x in r["rows"]:
                    if x["case"] == "short":
                        x["decode_tps"] = 131.0
        with open(j, "w", newline=chr(10)) as f:
            for r in rows:
                f.write(json.dumps(r) + chr(10))
        f = os.path.join(self.tmp, "nfv.json")
        if not os.path.exists(f):
            py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "s1q36fl.jsonl"), "s1-q36q4", "--arms", "warmup,base,base-late", "--all-attempts", "--file", f)
        return py(os.path.join(PFMERGED, "pf_verdict.py"), j, "--pack", "s1-q36q4", "--file", f, "--mode", "screen1", *extra)

    def test_verdict_real_fa_is_mixed_on_the_last_request(self):
        j = os.path.join(self.tmp, "lean_real.jsonl")
        lean_like(os.path.join(REAL, "s1q36fl.jsonl"), j)
        f = os.path.join(self.tmp, "nfr.json")
        py(os.path.join(PFMERGED, "pf_seed.py"), "add", os.path.join(REAL, "s1q36fl.jsonl"), "s1-q36q4", "--arms", "warmup,base,base-late", "--all-attempts", "--file", f)
        rc, out = py(os.path.join(PFMERGED, "pf_verdict.py"), j, "--pack", "s1-q36q4", "--file", f, "--mode", "screen1", "--needs-block-scope", "best")
        self.assertIn("VERDICT fa MIXED best long64k +56", out)       # MEASURED row: fa short last request 123.6 vs base 131.1 = -5.7%: the -3% guard says MIXED, not PROMOTE

    def test_verdict_scope_all_is_needs_block_scope_best_is_promote(self):
        rc, out = self._verdict()
        self.assertIn("VERDICT fa NEEDS-BLOCK", out)       # installed default: the 3% longdec32k floor voids the +56% prefill gain
        rc, out = self._verdict("--needs-block-scope", "best")
        self.assertIn("VERDICT fa PROMOTE best long64k", out)
        self.assertNotIn("VERDICT dense-mmq PROMOTE", out)

    def test_verdict_partial_floor(self):
        import pf_noise
        f = os.path.join(self.tmp, "nfp.json")
        db = pf_noise.load(f)
        db["entries"]["p"] = {"2026-12-05": {"cases": {"long64k": {"delta_pct": 0.15, "pass0_bias_pct": None}, "short": {"delta_pct": 0.4, "pass0_bias_pct": None}}}}
        db["floor"] = {"p": pf_noise.floors(db, "p")}
        json.dump(db, open(f, "w"))
        j = os.path.join(self.tmp, "leanp.jsonl")
        lean_like(os.path.join(REAL, "s1q36fl.jsonl"), j)
        rows = [json.loads(l) for l in open(j)]
        for r in rows:
            if r["arm"] == "fa":
                for x in r["rows"]:
                    if x["case"] == "short":
                        x["decode_tps"] = 131.0
        with open(j, "w", newline=chr(10)) as fh:
            for r in rows:
                fh.write(json.dumps(r) + chr(10))
        rc, out = py(os.path.join(PFMERGED, "pf_verdict.py"), j, "--pack", "p", "--file", f, "--mode", "screen1")
        self.assertIn("UNJUDGED", out)                       # longdec32k has no floor: default = the whole arm is unjudged
        rc, out = py(os.path.join(PFMERGED, "pf_verdict.py"), j, "--pack", "p", "--file", f, "--mode", "screen1", "--partial-floor")
        self.assertIn("VERDICT fa PROMOTE", out)
        self.assertIn("unfloored (not judged): longdec32k", out)

    # ---- s1_spec --lean and s1_sum --lean
    def _s1_stub(self):
        d = os.path.join(self.tmp, "s1stub")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        exe = os.path.join(d, "strata")
        spec = json.load(open(os.path.join(MIRROR, "s1", "specs", "1600-s1-q36-flags.json")))
        names = set()
        for a in spec["arms"].values():
            a["exe"] = exe.replace("\\", "/")
            names |= {k for k in a.get("env", {}) if k.startswith("STRATA_")} | {k for k in a.get("args", {}) if k.startswith("--")}
        open(exe, "wb").write(b"strata-q36 " + " ".join(sorted(names)).encode())
        sp = os.path.join(d, "spec.json")
        wjson(sp, spec)
        return d, exe.replace("\\", "/"), sp

    def test_s1_spec_default_and_lean(self):
        d, exe, sp = self._s1_stub()
        cfg = os.path.join(MIRROR, "s1", "cfg", "s1q36fl.json")
        rc, out = py(os.path.join(L2, "s1", "s1_spec.py"), sp, cfg, exe)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("lean ok", out)
        rc, out = py(os.path.join(L2, "s1", "s1_spec.py"), sp, cfg, exe, "--lean", PFSRC)
        self.assertEqual(rc, 0, out)
        self.assertIn("lean ok: arms ['base', 'fa', 'dense-mmq'] (dropped ['base-late', 'warmup']", out)
        # the original s1_spec.py prints the same default lines
        rc0, out0 = py(os.path.join(ORIG, "s1_s1_spec.py"), sp, cfg, exe)
        self.assertEqual(out0, out.replace("lean ok: arms ['base', 'fa', 'dense-mmq'] (dropped ['base-late', 'warmup']), drift_check False\n", ""))
        # a cfg whose late arm is not the spec's late arm is refused
        c2 = json.load(open(cfg))
        c2["late"] = "fa"
        c2p = os.path.join(d, "cfg2.json")
        wjson(c2p, c2)
        rc, out = py(os.path.join(L2, "s1", "s1_spec.py"), sp, c2p, exe, "--lean", PFSRC)
        self.assertEqual(rc, 2, out)

    def test_s1_sum_lean(self):
        d = os.path.join(self.tmp, "s1sum")
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        for arm, extra in (("base", ""), ("fa", "STRATA_Q36_FA_HEAVY_FIRST=1: the flash attention's blocks start longest first\n"), ("dense-mmq", "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n")):
            open(os.path.join(d, "%s-r0-a0.engine.log" % arm), "w").write("strata-q36: 40 tensors (layout checked), 12.3 GiB on the GPU\nstrata-q36: tier x\nhybrid experts: 74 of 256 per layer\nstrata-q36: context 131072 cells\n" + extra)
        j = os.path.join(self.tmp, "leanS.jsonl")
        lean_like(os.path.join(REAL, "s1q36fl.jsonl"), j)
        cfg = os.path.join(MIRROR, "s1", "cfg", "s1q36fl.json")
        sp = os.path.join(MIRROR, "s1", "specs", "1600-s1-q36-flags.json")
        o = os.path.join(self.tmp, "sumL.txt")
        rc, out = py(os.path.join(L2, "s1", "s1_sum.py"), j, d, cfg, o, sp, "--lean")
        self.assertEqual(rc, 0, out)
        txt = open(o).read()
        self.assertNotIn("MISSING ARM", txt)
        self.assertNotIn("base-late", txt)
        self.assertIn("S1 proof=ok", txt)
        self.assertIn("see the LEAN VERDICT below", txt)
        self.assertIn("short       base                     decode n=1", txt)       # one value: the last request of the case
        # without --lean the same files read MISSING ARM base-late (the old design needs the late arm)
        o2 = os.path.join(self.tmp, "sumO.txt")
        py(os.path.join(L2, "s1", "s1_sum.py"), j, d, cfg, o2, sp)
        self.assertIn("MISSING ARM base-late", open(o2).read())


def make_tree(base, orn_cases=None):
    """a stub tool tree (cwd of the stage after the env file): tools/pancake/abtest.py = the reference harness + a FAKE run hook; specs; ABTEST_PYTHON = the current python."""
    tree = os.path.join(base, "tree")
    shutil.rmtree(tree, ignore_errors=True)
    os.makedirs(os.path.join(tree, "tools", "pancake"))
    os.makedirs(os.path.join(tree, "bench", "specs"))
    os.makedirs(os.path.join(tree, "terminal", "serve"))
    hook = '''import os as _os, sys as _sys, json as _json
if _os.environ.get("FAKE_ABTEST") == "1":
    _a = _sys.argv; _spec = _json.load(open(_a[1])); _out = _a[_a.index("--out") + 1]
    _gain = dict(x.split("=") for x in _os.environ.get("FAKE_GAINS", "").split(",") if "=" in x)
    _confirm = "--tier" in _a and _a[_a.index("--tier") + 1] == "confirm"
    _k = int(_a[_a.index("--block") + 1]) if "--block" in _a else 1
    _names = list(_spec["arms"]); _order = (_names + _names[::-1]) if _confirm else _names
    _seen = {}
    with open(_out, "w") as _f:
        for _n in _order:
            _i = _seen.get(_n, 0); _seen[_n] = _i + 1
            _rows = []
            for _c in _spec["cases"]:
                _v = 100.0 * (1 + float(_gain.get(_n, 0)) / 100) * (1 + 0.003 * _i)
                for _p in range(_k if _confirm else 2):
                    _rows.append({"case": _c, "decode_tps": _v, "prompt_tps": _v * 10, "pass": _p})
            _f.write(_json.dumps({"arm": _n, "rep": _i, "attempt": 0, "regime": {"slow": False, "discarded": False}, "rows": _rows}) + "\\n")
    print("FAKE abtest wrote", _out)
    _sys.exit(0)
'''
    open(os.path.join(tree, "tools", "pancake", "abtest.py"), "w", newline="\n").write(hook + open(AB, encoding="utf-8").read())
    for f in ("quality_gate.py", "task_gate.py", "spec_lint.py"):
        open(os.path.join(tree, "tools", "pancake", f), "w").write("import sys\nsys.exit(0)\n")
    return tree


class ShellLean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="l2s-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.D = os.path.join(self.tmp, "D")
        shutil.rmtree(self.D, ignore_errors=True)
        os.makedirs(os.path.join(self.D, "results"))
        self.pf = os.path.join(self.D, "pf")
        os.makedirs(self.pf)
        for f in os.listdir(PFSRC):
            if f.startswith("pf_") and f != "pf_verdict.py" or f == "qinstall.py":
                if os.path.isfile(os.path.join(PFSRC, f)):
                    shutil.copy(os.path.join(PFSRC, f), self.pf)
        for f in ("pf_verdict.py", "pf_seed.py", "screen_lean.sh"):
            shutil.copy(os.path.join(L2, "pf", f), self.pf)
        self.tree = make_tree(self.tmp)
        spec = {"base": "x.json", "drift_check": True, "lossy": False, "prefill": False, "reps": 1, "cases": ["short", "edit"],
                "arms": {"warmup": {"exe": "e", "env": {}}, "ref": {"exe": "e", "env": {}, "config": {"log": "a"}}, "t1": {"exe": "e", "env": {"A": "1"}},
                         "ref-late": {"exe": "e", "env": {}, "config": {"log": "b"}}}}
        wjson(os.path.join(self.tree, "bench", "specs", "sc.json"), spec)
        # a noise floor: 0.5% on both cases
        wjson(os.path.join(self.D, "results", "noise-floor.json"),
              {"version": 1, "entries": {"pk": {"2026-12-05": {"cases": {"short": {"delta_pct": 0.5, "pass0_bias_pct": None}, "edit": {"delta_pct": 0.5, "pass0_bias_pct": None}}}}}})

    def sl(self, extra_env=None, name="scr", pmin="1000", pack="pk"):
        env = {"D": self.D.replace("\\", "/"), "ABTEST_PYTHON": sys.executable, "LEAN_PY": sys.executable, "FAKE_ABTEST": "1", "FAKE_GAINS": "t1=+5"}
        env.update(extra_env or {})
        script = ". '%s/screen_lean.sh'; screen_lean %s sc %s %s 600; echo RC=$?" % (self.pf.replace("\\", "/"), name, pmin, pack)
        return run(["sh", "-u", "-c", script], env=env, cwd=self.tree)

    def test_screen1_runs_lean_spec_and_verdict(self):
        rc, out = self.sl()
        self.assertIn("RC=0", out)
        spec = json.load(open(os.path.join(self.tree, "bench", "specs", "sc-lean.json")))
        self.assertEqual(list(spec["arms"]), ["ref", "t1"])
        self.assertIs(spec["drift_check"], False)
        rows = [json.loads(l) for l in open(os.path.join(self.D, "results", "scr.jsonl"))]
        self.assertEqual([r["arm"] for r in rows], ["ref", "t1"])                    # 2 starts, not 4 (no warmup, no late)
        so = open(os.path.join(self.D, "results", "scr.stdout")).read()
        self.assertIn("SCREEN_DONE rc=0 prefill-min=1000 lean=screen1", so)
        self.assertIn("VERDICT t1 PROMOTE", open(os.path.join(self.D, "results", "scr.pfverdict.txt")).read())

    def test_block_mode_args(self):
        rc, out = self.sl({"LEAN_BLOCK": "4"})
        self.assertIn("RC=0", out)
        rows = [json.loads(l) for l in open(os.path.join(self.D, "results", "scr.jsonl"))]
        self.assertEqual([r["arm"] for r in rows], ["ref", "t1", "t1", "ref"])        # A B B A: 2 starts per arm
        so = open(os.path.join(self.D, "results", "scr.stdout")).read()
        self.assertIn("lean=block", so)
        self.assertIn("OK tier=confirm reps=4 block=4 warmup=0 outlier=robust", open(os.path.join(self.D, "results", "scr.args.txt")).read())

    def test_moves_existing_jsonl_aside_and_refuses_bad_block(self):
        open(os.path.join(self.D, "results", "scr.jsonl"), "w").write("x" + chr(10))
        rc, out = self.sl()
        self.assertIn("RC=0", out)
        self.assertTrue([f for f in os.listdir(os.path.join(self.D, "results")) if f.startswith("scr.jsonl.partial-")])
        self.assertIn("VERDICT t1", open(os.path.join(self.D, "results", "scr.pfverdict.txt")).read())
        rc, out = self.sl({"LEAN_BLOCK": "9"}, name="scr2")                             # pf_lean refuses block outside 4..6: nothing started
        self.assertIn("RC=2", out)
        self.assertTrue(open(os.path.join(self.D, "results", "scr2.stdout")).read().startswith("REFUSED scr2"))
        self.assertFalse(os.path.exists(os.path.join(self.D, "results", "scr2.jsonl")))

    def test_harness_rejects_robust_with_screen(self):
        # the harness parser itself refuses the old combination: proves screen_lean builds the tail from pf_lean, not by hand
        rc, out = run([sys.executable, os.path.join(self.pf, "pf_harness_args.py"), "--abtest", os.path.join(self.tree, "tools", "pancake", "abtest.py"), "--", "bench/specs/sc.json", "--tier", "screen", "--outlier", "robust", "--out", "x.jsonl"])
        self.assertNotEqual(rc, 0, out)

    # ---- kn_run.sh / trn_run.sh dry runs (spec cut + guards; no engine, no card)
    def _kn_stub(self):
        k = os.path.join(self.D, "kn")
        shutil.copytree(os.path.join(L2, "kn"), k)
        shutil.copy(os.path.join(MIRROR, "kn", "kn_summary.py"), k)
        spec = json.load(open(os.path.join(MIRROR, "kn", "1700-kn-screen.json")))
        exe = os.path.join(self.D, "build-kn", "strata").replace("\\", "/")
        for a in spec["arms"].values():
            a["exe"] = exe
        wjson(os.path.join(k, "1700-kn-screen.json"), spec)
        os.makedirs(os.path.dirname(exe))
        open(exe, "w", newline=chr(10)).write("#!/bin/sh" + chr(10) + "exit 0" + chr(10))
        os.chmod(exe, 0o755)
        open(os.path.join(self.D, "results", "knmake.rc"), "w").write("0\n")
        data = os.path.join(self.D, "data")
        os.makedirs(os.path.join(data, "models", "IQ2_XS"))
        os.makedirs(os.path.join(data, "packs", "iq2_xs"))
        open(os.path.join(data, "models", "IQ2_XS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), "w").write("x")
        open(os.path.join(self.D, "env.sh"), "w").write("D=%s\n" % self.D.replace("\\", "/"))
        return k, exe, data

    def test_kn_dry_default_and_lean(self):
        k, exe, data = self._kn_stub()
        env = {"KN_D": self.D.replace("\\", "/"), "KN_ENVFILE": os.path.join(self.D, "env.sh").replace("\\", "/"), "KN_TREE": self.tree.replace("\\", "/"), "KN_EXE": exe,
               "KN_DATA": data.replace("\\", "/"), "KN_NVME": self.D.replace("\\", "/"), "KN_FLOOR_GIB": "1", "KN_DRYONLY": "1", "ABTEST_PYTHON": sys.executable, "PF_HERE": self.pf.replace("\\", "/")}
        rc, out = run(["sh", "-u", os.path.join(k, "kn_run.sh"), "screen"], env=env)
        self.assertEqual(rc, 0, out)
        self.assertIn("arms warmup,ref,t192,t256,rq,rq-unr8,rq-unr4,ref-late", out)         # default = the old design
        rc, out = run(["sh", "-u", os.path.join(k, "kn_run.sh"), "screen"], env=dict(env, PREREAD="1", PF_HERE=self.pf.replace("\\", "/") + "/nonexistent"))
        self.assertEqual(rc, 2, out)                                                         # PREREAD=1 without the pf tools: refused, nothing started
        rc, out = run(["sh", "-u", os.path.join(k, "kn_run.sh"), "screen"], env=dict(env, PREREAD="1"))
        self.assertEqual(rc, 0, out)
        self.assertIn("arms ref,t192,t256,rq,rq-unr8,rq-unr4", out)
        spec = json.load(open(os.path.join(self.D, "results", "knscreen.spec.json")))
        self.assertEqual(list(spec["arms"]), ["ref", "t192", "t256", "rq", "rq-unr8", "rq-unr4"])

    def _trn_stub(self):
        t = os.path.join(self.D, "trn")
        shutil.copytree(os.path.join(MIRROR, "trn"), t, ignore=lambda d, n: [x for x in n if x.endswith(".bundle")])
        shutil.copy(os.path.join(L2, "trn", "trn_run.sh"), t)
        spec = json.load(open(os.path.join(t, "1600-trn-screen.json")))
        exe = os.path.join(self.D, "build-trn", "strata").replace("\\", "/")
        for a in spec["arms"].values():
            a["exe"] = exe
        wjson(os.path.join(t, "1600-trn-screen.json"), spec)
        os.makedirs(os.path.dirname(exe))
        open(exe, "w", newline=chr(10)).write("#!/bin/sh" + chr(10) + "exit 0" + chr(10))
        os.chmod(exe, 0o755)
        open(os.path.join(self.D, "results", "trnmake.rc"), "w").write("0\n")
        data = os.path.join(self.D, "data")
        os.makedirs(os.path.join(data, "models", "IQ2_XS"), exist_ok=True)
        os.makedirs(os.path.join(data, "packs", "iq2_xs"), exist_ok=True)
        open(os.path.join(data, "models", "IQ2_XS", "Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), "w").write("x")
        open(os.path.join(self.D, "env.sh"), "w").write("D=%s\n" % self.D.replace("\\", "/"))
        return t, exe, data

    def test_trn_dry_default_and_lean(self):
        t, exe, data = self._trn_stub()
        env = {"TRN_D": self.D.replace("\\", "/"), "TRN_ENVFILE": os.path.join(self.D, "env.sh").replace("\\", "/"), "TRN_TREE": self.tree.replace("\\", "/"), "TRN_EXE": exe,
               "TRN_DATA": data.replace("\\", "/"), "TRN_NVME": self.D.replace("\\", "/"), "TRN_FLOOR_GIB": "1", "TRN_DRYONLY": "1", "ABTEST_PYTHON": sys.executable, "PF_HERE": self.pf.replace("\\", "/")}
        rc, out = run(["sh", "-u", os.path.join(t, "trn_run.sh"), "screen"], env=env)
        self.assertEqual(rc, 0, out)
        self.assertIn("TRN_DRYONLY ok", out)
        rc, out = run(["sh", "-u", os.path.join(t, "trn_run.sh"), "screen"], env=dict(env, PREREAD="1", PF_HERE=self.pf.replace("\\", "/") + "/nonexistent"))
        self.assertEqual(rc, 2, out)
        rc, out = run(["sh", "-u", os.path.join(t, "trn_run.sh"), "screen"], env=dict(env, PREREAD="1"))
        self.assertEqual(rc, 0, out)

    def test_trn_lean_end_to_end_with_fake_abtest(self):
        """the real trn spec through screen_lean in block mode: 5 arms, A..E E..A order, drift_check False, no warmup / late"""
        t, exe, data = self._trn_stub()
        env = {"TRN_D": self.D.replace("\\", "/"), "TRN_ENVFILE": os.path.join(self.D, "env.sh").replace("\\", "/"), "TRN_TREE": self.tree.replace("\\", "/"), "TRN_EXE": exe,
               "TRN_DATA": data.replace("\\", "/"), "TRN_NVME": self.D.replace("\\", "/"), "TRN_FLOOR_GIB": "1", "ABTEST_PYTHON": sys.executable, "PF_HERE": self.pf.replace("\\", "/"),
               "PREREAD": "1", "LEAN_BLOCK": "4", "LEAN_PY": sys.executable, "FAKE_ABTEST": "1", "FAKE_GAINS": "tail4=+25", "TRN_SCREEN_TIMEOUT": "600"}
        rc, out = run(["sh", "-u", os.path.join(t, "trn_run.sh"), "screen"], env=env)
        rows = [json.loads(l)["arm"] for l in open(os.path.join(self.D, "results", "trnscreen.jsonl"))]
        self.assertEqual(rows, ["ref", "tail7", "tail7r", "tail4", "tail4r", "tail4r", "tail4", "tail7r", "tail7", "ref"], out)
        v = open(os.path.join(self.D, "results", "trnscreen.pfverdict.txt")).read()
        self.assertIn("VERDICT tail4 ", v)
        self.assertIn("mode block", v)
        self.assertIn("lean=4", open(os.path.join(self.D, "results", "trnscreen.stdout")).read())


class S1Run(unittest.TestCase):
    """s1_run.sh through a TEST COPY whose GGUF path / size constants are replaced (the real ones are absolute box paths): every line this package added runs, the constants are the only change"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="l2r-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.D = os.path.join(self.tmp, "D")
        shutil.rmtree(self.D, ignore_errors=True)
        D = self.D.replace("\\", "/")
        os.makedirs(self.D + "/results")
        self.pf = self.D + "/pf"
        shutil.copytree(PFMERGED, self.pf)
        self.tree = make_tree(self.D)
        sd = self.D + "/s1"
        shutil.copytree(os.path.join(L2, "s1"), sd)
        shutil.copy(os.path.join(MIRROR, "s1", "s1_common.sh"), sd)
        shutil.copytree(os.path.join(MIRROR, "s1", "cfg"), sd + "/cfg")
        shutil.copytree(os.path.join(MIRROR, "s1", "specs"), sd + "/specs")
        exe = D + "/build-d24/strata"
        os.makedirs(self.D + "/build-d24")
        spec = json.load(open(sd + "/specs/1600-s1-q36-flags.json"))
        names = set()
        for a in spec["arms"].values():
            a["exe"] = exe
            names |= {k for k in a.get("env", {}) if k.startswith("STRATA_")} | {k for k in a.get("args", {}) if k.startswith("--")}
        wjson(sd + "/specs/1600-s1-q36-flags.json", spec)
        open(exe, "wb").write(b"#!/bin/sh" + chr(10).encode() + b"strata-q36 " + " ".join(sorted(names)).encode() + chr(10).encode())
        os.chmod(exe, 0o755)
        open(self.D + "/env-d24.sh", "w", newline=chr(10)).write("cd '%s' || exit 1" % self.tree.replace("\\", "/") + chr(10) + "export ABTEST_PYTHON='%s' FAKE_ABTEST=1 LEAN_PY='%s'" % (sys.executable.replace("\\", "/"), sys.executable.replace("\\", "/")) + chr(10))
        os.makedirs(self.D + "/mrgwt/bench/results/2026-12-02-arch")
        open(self.D + "/mrgwt/bench/results/2026-12-02-arch/screenp.sh", "w").write("screenp() { echo OLD-SCREENP-CALLED; return 0; }" + chr(10))
        os.makedirs(self.D + "/tfa")
        open(self.D + "/tfa/qwen36-ud-q4_k_xl-q36-box.json", "w").write("{}")
        os.makedirs(self.D + "/data/packs/qwen36-ud-q4_k_xl/tokenizer")
        open(self.D + "/data/packs/qwen36-ud-q4_k_xl/tokenizer/vocab.json", "w").write("{}")
        open(self.D + "/model.gguf", "w").write("0123456789")
        open(self.D + "/model.gguf.done", "w").write("55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1" + chr(10))
        txt = open(sd + "/s1_run.sh", newline="").read()
        txt = txt.replace("G=/home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "G=%s/model.gguf" % D).replace("22853663008", "10")
        txt = txt.replace("SCREENP=$D/mrgwt/bench/results/2026-12-02-arch/screenp.sh", "SCREENP=$D/mrgwt/bench/results/2026-12-02-arch/screenp.sh")
        open(sd + "/s1_run.sh", "w", newline=chr(10)).write(txt)
        self.env = {"S1_D": D, "S1_W": D + "/s1", "S1_R": D + "/results", "S1_NVME": D, "S1_DATA": D + "/data", "S1_FLOOR_GIB": "1", "PF_HERE": self.pf.replace("\\", "/")}
        # a floor for the lean verdict
        wjson(self.D + "/results/noise-floor.json", {"version": 1, "entries": {"s1-q36q4": {"2026-12-05": {"cases": {c: {"delta_pct": 0.3, "pass0_bias_pct": None} for c in ("short", "long64k", "longdec32k")}}}}})

    def go(self, *args, env=None):
        return run(["sh", "-u", self.D + "/s1/s1_run.sh", *args], env=dict(self.env, **(env or {})))

    def test_check_default_and_lean(self):
        rc, out = self.go("s1q36fl", "--check")
        self.assertEqual(rc, 0, out)
        self.assertIn("command: screenp s1q36fl 1600-s1-q36-flags 200", out)
        rc, out = self.go("s1q36fl", "--check", env={"PREREAD": "1"})
        self.assertEqual(rc, 0, out)
        self.assertIn("lean ok: arms ['base', 'fa', 'dense-mmq']", out)
        self.assertIn("lean args: --tier screen --reps 1 --retries 2", out)
        self.assertIn("screen_lean s1q36fl 1600-s1-q36-flags 200 s1-q36q4", out)

    def test_lean_refusals(self):
        rc, out = self.go("s1r9", "--check", env={"PREREAD": "1"})
        self.assertEqual(rc, 2, out)
        self.assertIn("wired for s1q36fl / s1q36res only", out)
        rc, out = self.go("s1q36fl", "--check", env={"PREREAD": "1", "LEAN_BLOCK": "4"})
        self.assertEqual(rc, 2, out)
        rc, out = self.go("s1q36fl", "--check", env={"PREREAD": "1", "PF_HERE": self.pf.replace("\\", "/") + "/none"})
        self.assertEqual(rc, 2, out)

    def test_lean_full_run_fake_abtest(self):
        rc, out = self.go("s1q36fl", env={"PREREAD": "1", "FAKE_GAINS": "fa=+30"})
        so = open(self.D + "/results/s1q36fl.stdout").read()
        self.assertIn("lean=screen1", so)
        self.assertIn("S1_DONE label=s1q36fl", out + so)
        rows = [json.loads(l)["arm"] for l in open(self.D + "/results/s1q36fl.jsonl")]
        self.assertEqual(rows, ["base", "fa", "dense-mmq"])
        summ = open(self.D + "/results/s1q36fl-summary.txt").read()
        self.assertIn("== LEAN VERDICT", summ)
        self.assertIn("VERDICT fa PROMOTE", summ)
        self.assertNotIn("OLD-SCREENP-CALLED", so)

    def test_default_run_uses_screenp(self):
        rc, out = self.go("s1q36fl")
        self.assertIn("OLD-SCREENP-CALLED", out + open(self.D + "/results/s1q36fl.stdout").read())


class Install(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="l2i-")
        cls.base = os.path.join(cls.tmp, "base")

        def ign(d, names):
            return [n for n in names if n in ("__pycache__", "rd", "pf") or (os.path.isfile(os.path.join(d, n)) and os.path.getsize(os.path.join(d, n)) > 400000)]
        shutil.copytree(MIRROR, cls.base, ignore=ign)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.D = os.path.join(self.tmp, "D")
        shutil.rmtree(self.D, ignore_errors=True)
        shutil.copytree(self.base, self.D, ignore=lambda d, n: [x for x in n if x in ("inkling", "dev27wt", "mrgwt", "pos27wt", "p24wt", "_home")] if d == self.base else [])
        for w in ("inkling", "dev27wt", "mrgwt", "pos27wt", "p24wt", "_home"):
            if os.path.isdir(os.path.join(self.base, w)):
                shutil.copytree(os.path.join(self.base, w), os.path.join(self.D, w))
        shutil.copy(os.path.join(L2, "live", "stages.txt"), os.path.join(self.D, "stages.txt"))
        shutil.copy(os.path.join(L2, "live", "run.log"), os.path.join(self.D, "run.log"))
        self.pf = os.path.join(self.D, "pf")
        os.makedirs(self.pf)
        for f in os.listdir(PFSRC):
            if (f.startswith("pf_") or f == "qinstall.py") and os.path.isfile(os.path.join(PFSRC, f)):
                shutil.copy(os.path.join(PFSRC, f), self.pf)
        shutil.copy(os.path.join(PFSRC, "lean", "ft_run.sh"), os.path.join(self.D, "ft", "ft_run.sh"))     # the live ft_run.sh is the lean copy of install_speedup (sha dda38c...)
        self.stage = os.path.join(self.pf, "lean2")                                                           # the staged package, as scp'd
        shutil.copytree(L2, self.stage, ignore=shutil.ignore_patterns("live", "orig", "tests", "__pycache__", "*.diff", "*.txt"))
        for f in ("pf_seed.py", "screen_lean.sh"):
            shutil.copy(os.path.join(L2, "pf", f), os.path.join(self.pf, f))
        self.st = os.path.join(self.D, "stages.txt")
        self.orig = open(self.st, "rb").read()
        self.last = [l for l in self.orig.decode().split("\n") if l.strip() and not l.startswith("#")][-1].split("|")[0]

    def inst(self, *args, runlog=None, expect=True):
        a = [sys.executable, os.path.join(self.stage, "install_lean2.py"), "--d", self.D, "--logical-root", ROOT, "--map", "/home/dan/clone-of-d=" + os.path.join(self.D, "_home"),
             "--free-gib", "73", "--no-lint", "--runlog", runlog or os.path.join(self.D, "run.log")]
        if "--undo" not in args and expect:
            a += ["--expect-last", self.last]
        env = dict(os.environ, MSYS_NO_PATHCONV="1", PF_STAGE_DIR=self.pf)
        r = subprocess.run(a + list(args), capture_output=True, text=True, env=env)
        return r.returncode, r.stdout + r.stderr

    def test_dry_run_writes_nothing(self):
        rc, out = self.inst("--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(out.count("PLAN  REWRITE"), 7, out)
        self.assertEqual(out.count("PLAN  INSERT"), 2, out)
        open(os.path.join(HERE, "dryrun_out.txt"), "w", newline=chr(10)).write(out.replace(self.D.replace(chr(92), "/"), "$D").replace(self.D, "$D"))      # kept as the PC preflight record of the patched lines
        self.assertFalse(os.path.exists(self.st + ".bak-lean3"))
        self.assertNotIn("PF    FAIL", out)

    def test_install_then_undo(self):
        rc, out = self.inst()
        self.assertEqual(rc, 0, out)
        open(os.path.join(HERE, "install_run_out.txt"), "w", newline=chr(10)).write(out.replace(self.D.replace(chr(92), "/"), "$D").replace(self.D, "$D"))      # the preflight of the LEAN scripts (files are swapped before the preflight in a real install)
        new = open(self.st, "rb").read().decode().split(chr(10))
        self.assertEqual(open(self.st + ".bak-lean3", "rb").read(), self.orig)
        by = {l.split("|")[0]: l for l in new}
        self.assertIn("|PREREAD=1 RD_STAGE=nbs1-q36fl ", by["nbs1-q36fl"])
        self.assertIn("|PREREAD=1 RD_STAGE=nbs1-q36res ", by["nbs1-q36res"])
        self.assertIn("|PREREAD=1 LEAN_BLOCK=4 RD_STAGE=nbtrnscreen ", by["nbtrnscreen"])
        self.assertIn("|PREREAD=1 RD_STAGE=nbkn-screen ", by["nbkn-screen"])
        self.assertIn("|PREREAD=1 RD_STAGE=nbft-q36o-d1 ", by["nbft-q36o-d1"])
        q = by["nbq36pf27-orn"]
        self.assertIn("screen_lean q36pf-scr-orn 1470-q36pf-screen-ornith 50 ft-q36orn'", q)
        self.assertNotIn("screenp", q)
        self.assertNotIn(" 100'", q)
        names = [l.split("|")[0] for l in new]
        self.assertEqual(names.index("pfseed-s1q36") + 1, names.index("nbs1-q36fl"))
        self.assertEqual(names.index("pfseed-ft-q36orn") + 1, names.index("nbft-q36o-d1"))
        self.assertIn("pf_seed.py add", by["pfseed-s1q36"])
        self.assertNotIn("abtest", "".join(by[n] for n in ("pfseed-s1q36", "pfseed-ft-q36orn")))
        # untouched lines byte-identical, including the install_speedup lines that carry PREREAD=1
        chg = {"nbs1-q36fl", "nbs1-q36res", "nbtrnscreen", "nbkn-screen", "nbq36pf27-orn", "nbft-q36o-d1", "nbft-q36o-p1"}
        self.assertEqual([x for x in self.orig.decode().split("\n") if x.split("|")[0] not in chg], [x for x in new if x.split("|")[0] not in chg and not x.startswith("pfseed-")])
        for rel, staged in (("s1/s1_run.sh", "s1/s1_run.sh"), ("s1/s1_sum.py", "s1/s1_sum.py"), ("kn/kn_run.sh", "kn/kn_run.sh"), ("trn/trn_run.sh", "trn/trn_run.sh"), ("ft/ft_run.sh", "ft/ft_run.sh"), ("pf/pf_verdict.py", "pf/pf_verdict.py")):
            self.assertEqual(sha(os.path.join(self.D, rel)), sha(os.path.join(self.stage, staged)))
            self.assertTrue(os.path.exists(os.path.join(self.D, rel + ".bak-lean3")))
        rc2, out2 = self.inst()
        self.assertEqual(rc2, 2, out2)                                   # backup of this tag exists
        rc3, out3 = self.inst("--undo")
        self.assertEqual(rc3, 0, out3)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(sha(os.path.join(self.D, "s1/s1_run.sh")), "087f0097b92023d7fc7749e3da27baebe462dc893375f9aaf6f9216c6d3f0505")
        self.assertEqual(sha(os.path.join(self.D, "ft/ft_run.sh")), "dda38c0c0acba2fba7e9c937688159c30b42b26fdab031df52c80b2077d69c3c")

    def test_expect_last_wrong(self):
        r = subprocess.run([sys.executable, os.path.join(self.stage, "install_lean2.py"), "--d", self.D, "--expect-last", "nope", "--dry-run"], capture_output=True, text=True, env=dict(os.environ, PF_STAGE_DIR=self.pf))
        self.assertEqual(r.returncode, 2, r.stdout)
        rc, out = self.inst("--dry-run", expect=False)
        self.assertEqual(rc, 2, out)

    def test_running_family_blocks_swap(self):
        for run_stage in ("nbs1-r9", "nbkn-screen", "nbtrnscreen", "nbft-q4-p2", "nbq36pf27-qw"):
            rl = os.path.join(self.tmp, "run.log")
            open(rl, "w").write(open(os.path.join(self.D, "run.log")).read() + "2026-12-05 17:00:00 START %s\n" % run_stage)
            rc, out = self.inst(runlog=rl)
            self.assertEqual(rc, 2, run_stage + out)
            self.assertEqual(open(self.st, "rb").read(), self.orig)

    def test_unrelated_running_stage_is_fine(self):
        rl = os.path.join(self.tmp, "run.log")
        open(rl, "w").write(open(os.path.join(self.D, "run.log")).read() + "2026-12-05 17:00:00 START gp-mf-b\n")
        rc, out = self.inst("--dry-run", runlog=rl)
        self.assertEqual(rc, 0, out)

    def test_changed_live_file_refused(self):
        open(os.path.join(self.D, "kn/kn_run.sh"), "ab").write(b"\n# edited by someone\n")
        rc, out = self.inst()
        self.assertEqual(rc, 2, out)
        self.assertIn("differs from the file the lean2 copy was built on", out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertFalse(os.path.exists(os.path.join(self.D, "s1/s1_run.sh.bak-lean3")))      # nothing swapped before the refusal reached the second file? (s1 is first in the table)

    def test_new_file_not_placed_or_different(self):
        os.remove(os.path.join(self.pf, "pf_seed.py"))
        rc, out = self.inst("--dry-run")
        self.assertEqual(rc, 2, out)
        self.assertIn("not placed yet", out)
        open(os.path.join(self.pf, "pf_seed.py"), "w").write("# other\n")
        rc, out = self.inst("--dry-run")
        self.assertEqual(rc, 2, out)

    def test_marker_clash_on_seed_rolls_back(self):
        open(os.path.join(self.D, "state", "pfseed-s1q36.done"), "w").close()
        rc, out = self.inst()
        self.assertEqual(rc, 4, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(sha(os.path.join(self.D, "s1/s1_run.sh")), "087f0097b92023d7fc7749e3da27baebe462dc893375f9aaf6f9216c6d3f0505")

    def test_marked_stage_skipped_and_skip_flag(self):
        open(os.path.join(self.D, "state", "nbtrnscreen.done"), "w").close()
        rc, out = self.inst("--dry-run", "--skip", "kn,ornft")
        self.assertEqual(rc, 0, out)
        self.assertIn("SKIP     nbtrnscreen", out)
        self.assertEqual(out.count("PLAN  REWRITE"), 3, out)       # s1 x2 + q36pf
        self.assertEqual(out.count("PLAN  INSERT"), 2, out)

    def test_modes(self):
        rc, out = self.inst("--dry-run", "--trn-mode", "old", "--kn-mode", "block")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PLAN  REWRITE"), 6, out)
        rc, out = self.inst("--kn-mode", "block", "--trn-mode", "screen1")
        self.assertEqual(rc, 0, out)
        txt = open(self.st).read()
        self.assertIn("nbkn-screen|5|PREREAD=1 LEAN_BLOCK=4 RD_STAGE", txt)
        self.assertIn("nbtrnscreen|5|PREREAD=1 RD_STAGE", txt)

    def test_kvw_orn_opt_in(self):
        rc, out = self.inst("--kvw-orn")
        self.assertEqual(rc, 0, out)
        txt = open(self.st).read()
        self.assertIn(" kvw-c-orn orn 1473-q36kv-conf-orn-l32 50 5400", txt)
        self.assertTrue(os.path.exists(os.path.join(self.D, "q36kv", "specs", "1473-q36kv-conf-orn-l32.json")))
        rc, out = self.inst("--undo")
        self.assertEqual(rc, 0, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)


if __name__ == "__main__":
    unittest.main()
