#!/usr/bin/env python3
"""test_pf_stage.py - stub tests of pf_stage.py / pf_harness_args.py / qinstall.py (python3 -m unittest, run from the preflight dir).  No box, no GPU.
The REAL failing lines of 2026-12-05 (stages.txt read-only from the box) are fed against a stub copy built from real files (tests/mkstub.py)."""
import sys as _s0
_s0.dont_write_bytecode = True
import io, json, os, shutil, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
PF = os.path.dirname(HERE)
sys.path.insert(0, PF)
sys.path.insert(0, HERE)
import mkstub, pf_stage, pf_harness_args as H

L = "/home/dan/clone-of-d/pancake-box/leads-test"
AB = os.path.join(HERE, "abtest_ref.py")
LIVE = {l.split("|")[0]: l.rstrip("\n") for l in open(os.path.join(PF, "live", "stages.live.txt"), encoding="utf-8") if l.strip() and not l.startswith("#")}


def run_pf(d, lines, extra=(), free=38):
    buf = io.StringIO()
    args = ["--d", d, "--no-lint", "--free-gib", str(free), "--stages", os.path.join(d, "stages.txt")] + list(extra)
    for l in lines:
        args += ["--line", l]
    with redirect_stdout(buf):
        rc = pf_stage.main(args)
    out = {}
    for ln in buf.getvalue().splitlines():
        if ln.startswith(("PASS ", "WARN ", "FAIL ", "SKIP ")):
            lvl, rest = ln.split(" ", 1)
            nm, why = rest.split(": ", 1)
            out[nm] = (lvl, why)
    return rc, out


def stub(variant, drop=()):
    d = tempfile.mkdtemp(prefix="pfstub-")
    mkstub.build(d, variant)
    lines = [l for l in open(os.path.join(d, "stages.txt"), encoding="utf-8") if l.split("|")[0] not in drop]
    open(os.path.join(d, "stages.txt"), "w", newline="\n", encoding="utf-8").write("".join(lines))
    return d


class HarnessArgs(unittest.TestCase):
    def chk(self, *a):
        return H.check_args(AB, list(a))

    def test_screen_robust_fails(self):
        st, msg, _ = self.chk("s.json", "--tier", "screen", "--reps", "1", "--outlier", "robust", "--out", "x")
        self.assertEqual(st, "FAIL")
        self.assertIn("--outlier robust", msg)

    def test_screen_block_fails(self):
        self.assertEqual(self.chk("s.json", "--tier", "screen", "--block", "5", "--out", "x")[0], "FAIL")

    def test_confirm_block_robust_ok(self):
        st, _, ns = self.chk("s.json", "--tier", "confirm", "--block", "5", "--warmup", "1", "--outlier", "robust", "--reps", "10", "--out", "x")
        self.assertEqual((st, ns["block"], ns["warmup"]), ("OK", 5, 1))

    def test_drift_flag_needs_screen(self):
        self.assertEqual(self.chk("s.json", "--tier", "confirm", "--drift-check", "--out", "x")[0], "FAIL")

    def test_unknown_and_bad_choice(self):
        self.assertEqual(self.chk("s.json", "--bogus", "--out", "x")[0], "FAIL")
        self.assertEqual(self.chk("s.json", "--tier", "screenx", "--out", "x")[0], "FAIL")
        self.assertEqual(self.chk("s.json")[0], "FAIL")   # --out is required

    def test_extract_commands(self):
        txt = 'CMD="$PY tools/pancake/abtest.py bench/specs/nbtrio-$TAGS.json --tier screen --reps 1 --outlier robust --regime-prefill-min $PMIN --out $R/x.jsonl"\n' \
              '[ -f "$TREE/tools/pancake/abtest.py" ] || exit 2\n# $PY tools/pancake/abtest.py --bogus\n' \
              'timeout -k 100 14400 $ABTEST_PYTHON tools/pancake/abtest.py bench/specs/$2.json --tier screen --regime-all --regime-prefill-min $PMIN --out $D/results/$1.jsonl > $D/results/$1.stdout 2>&1\n'
        c = H.extract_commands(txt)
        self.assertEqual(len(c), 2)
        self.assertIn("--outlier", c[0][1])
        self.assertEqual(H.check_args(AB, c[0][1])[0], "FAIL")
        self.assertEqual(H.check_args(AB, c[1][1])[0], "OK")


class RealLines(unittest.TestCase):
    """The failing lines of 2026-12-05, against the stub of the failing situation ('bad') and of the fixed one ('fixed')."""

    def test_trio_outlier_robust_and_stale_jsonl_fail(self):
        d = stub("bad", drop=("nbtrio-iq2xs",))
        rc, out = run_pf(d, [LIVE["nbtrio-iq2xs"]])
        lvl, why = out["nbtrio-iq2xs"]
        self.assertEqual(lvl, "FAIL")
        self.assertIn("--outlier robust", why)                          # run.log 03:45:23 FAIL rc=2 (abtest rejected the arguments)
        self.assertIn("refuses to overwrite", why)                           # run.log 09:22:01 ERROR ...jsonl exists (never overwritten)
        self.assertEqual(rc, 1)
        shutil.rmtree(d)

    def test_trio_fixed_script_no_fail(self):
        d = stub("fixed", drop=("nbtrio-iq2xs",))
        rc, out = run_pf(d, [LIVE["nbtrio-iq2xs"]])
        self.assertNotEqual(out["nbtrio-iq2xs"][0], "FAIL", out["nbtrio-iq2xs"][1])
        self.assertEqual(rc, 0)
        shutil.rmtree(d)

    def test_trio_fixed_script_with_stale_jsonl_warns_move_aside(self):
        d = stub("fixed", drop=("nbtrio-iq2xs",))
        open(os.path.join(d, "results", "nbtrio-iq2xs.jsonl"), "w").write("{}\n")
        rc, out = run_pf(d, [LIVE["nbtrio-iq2xs"]])
        self.assertEqual(out["nbtrio-iq2xs"][0], "WARN")
        self.assertIn("moves an existing jsonl aside", out["nbtrio-iq2xs"][1])
        shutil.rmtree(d)

    def test_kvw_preset_missing_in_worktree_fails(self):
        d = stub("bad", drop=("nbkvw-c-q6",))
        rc, out = run_pf(d, [LIVE["nbkvw-c-q6"]])
        lvl, why = out["nbkvw-c-q6"]
        self.assertEqual(lvl, "FAIL")
        self.assertIn("qwen36-ud-q4_k_xl-q36-box.json missing in tree pos27wt", why)
        self.assertIn("p24wt", why)                                      # it existed only there
        shutil.rmtree(d)

    def test_kvw_preset_present_passes_or_warns(self):
        d = stub("fixed", drop=("nbkvw-c-q6",))
        rc, out = run_pf(d, [LIVE["nbkvw-c-q6"]])
        self.assertNotEqual(out["nbkvw-c-q6"][0], "FAIL", out["nbkvw-c-q6"][1])
        shutil.rmtree(d)

    def test_ft_run_on_the_box_has_outlier_robust_with_screen(self):
        # MEASURED 2026-12-05 10:02: the queued nbft-* stages use the ft_run.sh below; every one of them would fail in abtest's argparse
        d = stub("fixed", drop=("nbft-iq2-d1",))
        rc, out = run_pf(d, [LIVE["nbft-iq2-d1"]])
        self.assertEqual(out["nbft-iq2-d1"][0], "FAIL")
        self.assertIn("--outlier robust", out["nbft-iq2-d1"][1])
        shutil.rmtree(d)

    def test_ft_run_fixed_copy_passes_harness_check(self):
        d = stub("fixed", drop=("nbft-iq2-d1",))
        p = os.path.join(d, "ft", "ft_run.sh")
        t = open(p, encoding="utf-8").read().replace("--reps 1 --outlier robust --no-early-stop", "--reps 1 --no-early-stop")
        open(p, "w", newline="\n", encoding="utf-8").write(t)
        rc, out = run_pf(d, [LIVE["nbft-iq2-d1"]])
        self.assertNotIn("harness rejects", out["nbft-iq2-d1"][1])
        shutil.rmtree(d)

    def test_lean_ft_run_and_trio_copies_pass_the_harness_check(self):
        d = stub("fixed", drop=("nbft-iq2-d1", "nbtrio-iq2xs"))
        shutil.copyfile(os.path.join(PF, "lean", "ft_run.sh"), os.path.join(d, "ft", "ft_run.sh"))
        shutil.copyfile(os.path.join(PF, "lean", "nb_trio.sh"), os.path.join(d, "nb102", "nb_trio.sh"))
        rc, out = run_pf(d, [LIVE["nbft-iq2-d1"], LIVE["nbtrio-iq2xs"]])
        for n in ("nbft-iq2-d1", "nbtrio-iq2xs"):
            self.assertNotIn("harness rejects", out[n][1], out[n][1])
            self.assertNotEqual(out[n][0], "FAIL", out[n][1])
        shutil.rmtree(d)


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.d = stub("fixed")
        os.makedirs(os.path.join(self.d, "syn"), exist_ok=True)

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def script(self, name, text):
        open(os.path.join(self.d, "syn", name), "w", newline="\n", encoding="utf-8").write(text)
        return "%s/syn/%s" % (L, name)

    def test_pass(self):
        s = self.script("ok.sh", "#!/bin/sh\nset -u\necho hi\n")
        rc, out = run_pf(self.d, ["zz-ok|1|sh %s" % s])
        self.assertEqual(out["zz-ok"][0], "PASS")
        self.assertEqual(rc, 0)

    def test_gate_word_in_line(self):
        s = self.script("ok.sh", "echo hi\n")
        rc, out = run_pf(self.d, ["zz-g|1|sh %s && ctest" % s])
        self.assertEqual(out["zz-g"][0], "FAIL")
        self.assertIn("gate word 'ctest'", out["zz-g"][1])

    def test_gate_word_in_script_is_fine(self):
        s = self.script("g.sh", "echo ctest abtest strata\n")
        self.assertEqual(run_pf(self.d, ["zz-g2|1|sh %s" % s])[1]["zz-g2"][0], "PASS")

    def test_crlf_and_syntax_error(self):
        s = self.script("crlf.sh", "echo hi\n")
        open(os.path.join(self.d, "syn", "crlf.sh"), "wb").write(b"echo hi\r\n")
        self.assertIn("CR in script", run_pf(self.d, ["zz-c|1|sh %s" % s])[1]["zz-c"][1])
        s2 = self.script("bad.sh", "if then fi (\n")
        self.assertIn("sh -n", run_pf(self.d, ["zz-b|1|sh %s" % s2])[1]["zz-b"][1])

    def test_missing_file_and_marker_and_duplicate(self):
        rc, out = run_pf(self.d, ["zz-m|1|sh %s/syn/nope.sh" % L])
        self.assertIn("missing file", out["zz-m"][1])
        rc, out = run_pf(self.d, ["a102n|1|echo hi"])          # state/a102n.done exists on the box
        self.assertIn("marker clash", out["a102n"][1])
        rc, out = run_pf(self.d, ["build|1|echo hi"])          # a name already in stages.txt
        self.assertIn("duplicate stage name", out["build"][1])

    def test_duplicate_inside_candidates(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pf_stage.main(["--d", self.d, "--no-lint", "--free-gib", "38", "--stages", os.path.join(self.d, "stages.txt"), "--line", "zz-d|1|echo a", "--line", "zz-d|1|echo b"])
        self.assertEqual(rc, 1)
        self.assertIn("FAIL zz-d: duplicate", buf.getvalue())

    def test_jsonl_exists_refuse_vs_moveaside(self):
        open(os.path.join(self.d, "results", "zz-r.jsonl"), "w").write("{}\n")
        s = self.script("refuse.sh", '#!/bin/sh\nR=/x/results\n[ ! -s "$R/zz-r.jsonl" ] || { echo "ERROR $R/zz-r.jsonl exists (never overwritten: move it by hand)"; exit 2; }\n')
        rc, out = run_pf(self.d, ["zz-r|1|sh %s" % s])
        self.assertEqual(out["zz-r"][0], "FAIL")
        s = self.script("moves.sh", '#!/bin/sh\nR=/x/results\n[ ! -s "$R/zz-r.jsonl" ] || mv "$R/zz-r.jsonl" "$R/zz-r.jsonl.partial-1"\n')
        self.assertEqual(run_pf(self.d, ["zz-r|1|sh %s" % s])[1]["zz-r"][0], "WARN")

    def test_disk_floor(self):
        s = self.script("fl.sh", "#!/bin/sh\nneed_floor /x 25\n")
        rc, out = run_pf(self.d, ["zz-f|1|sh %s" % s], free=19)
        self.assertEqual(out["zz-f"][0], "FAIL")
        self.assertIn("below the stage's declared floor 25", out["zz-f"][1])
        big = os.path.join(self.d, "syn", "big.gguf")
        open(big, "wb").write(b"0")
        real_size = os.path.getsize
        pf_stage.os.path.getsize = lambda p: 15 * 2 ** 30 if p.endswith("big.gguf") else real_size(p)   # a 15 GiB model file (the 'copy would leave 19 GiB' refusal of 12-05); no real file of that size is made
        s2 = self.script("cp.sh", "#!/bin/sh\nneed_floor /x 25\ncp \"$1\" /x/\n")
        rc, out = run_pf(self.d, ["zz-cp|1|sh %s %s/syn/big.gguf" % (s2, L)], free=34)
        self.assertEqual(out["zz-cp"][0], "FAIL", out["zz-cp"][1])
        pf_stage.os.path.getsize = real_size
        self.assertIn("would leave", out["zz-cp"][1])

    def test_order_dependency(self):
        s = self.script("dep.sh", '#!/bin/sh\nR=/x/results\n[ "$(cat "$R/zz-first.rc" 2>/dev/null)" = 0 ] || exit 2\n')
        rc, out = run_pf(self.d, ["zz-dep|1|sh %s" % s])
        self.assertEqual(out["zz-dep"][0], "FAIL")
        self.assertIn("order dependency", out["zz-dep"][1])
        buf = io.StringIO()
        with redirect_stdout(buf):
            pf_stage.main(["--d", self.d, "--no-lint", "--free-gib", "38", "--stages", os.path.join(self.d, "stages.txt"), "--line", "zz-first|1|echo a", "--line", "zz-dep|1|sh %s" % s])
        self.assertIn("PASS zz-dep", buf.getvalue())            # the producing stage is earlier in the candidate list

    def test_rd_run_needs_102_build_and_make_stage(self):
        rc, out = run_pf(self.d, ["zz-rd|1|RD_STAGE=zz-rd sh %s/nb102/rd_run.sh build-pos27 echo hi" % L])
        self.assertIn("not a build-*-102 dir", out["zz-rd"][1])
        os.remove(os.path.join(self.d, "results", "nbmake-dev27-102.rc"))
        shutil.rmtree(os.path.join(self.d, "build-dev27-102"))
        st = os.path.join(self.d, "stages.txt")
        open(st, "w", newline="\n", encoding="utf-8").write("".join(l for l in open(st, encoding="utf-8") if not l.startswith("nbmake-dev27-102|")))   # no build stage earlier in the queue
        rc, out = run_pf(self.d, ["zz-rd2|1|RD_STAGE=zz-rd2 sh %s/nb102/rd_run.sh build-dev27-102 echo hi" % L])
        self.assertEqual(out["zz-rd2"][0], "FAIL")
        self.assertIn("nbmake-dev27-102", out["zz-rd2"][1])

    def test_spec_rocm_rules(self):
        for wt in ("dev27wt", "pos27wt"):
            json.dump({"env": {}, "args": []}, open(os.path.join(self.d, wt, "configs/pancake/zz-noenv.json"), "w"))
        spec = {"base": "configs/pancake/zz-noenv.json", "arms": {"a": {"exe": "%s/build-pos27/strata" % L, "env": {"X": "1"}}, "b": {"exe": "%s/build-pos27-102/strata" % L, "env": {"STRATA_ROCM_ROOT": "/opt/rocm/core-10.0"}}}}
        os.makedirs(os.path.join(self.d, "syn", "specs"), exist_ok=True)
        json.dump(spec, open(os.path.join(self.d, "syn", "specs", "zz1.json"), "w"))
        s = self.script("sp.sh", "#!/bin/sh\necho hi\n")
        rc, out = run_pf(self.d, ["zz-sp|1|sh %s zz1 core-10.2" % s])
        self.assertEqual(out["zz-sp"][0], "FAIL")
        self.assertIn("10.0 names", out["zz-sp"][1])
        self.assertIn("STRATA_ROCM_ROOT", out["zz-sp"][1])


class QueueLiveScan(unittest.TestCase):
    def test_live_queue_scan_runs_and_skips_marked(self):
        d = stub("fixed")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pf_stage.main(["--d", d, "--no-lint", "--free-gib", "38", "--stages", os.path.join(d, "stages.txt"), "--queue"])
        txt = buf.getvalue()
        self.assertIn("SKIP", txt)
        self.assertRegex(txt, r"pf_stage: \d+ stage\(s\)")
        shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
