"""test_lint_hook.py - pf_stage calls the tree's spec_lint.py on a spec the stage names (a fake spec_lint stands in: the real one needs git + the repo)."""
import sys as _s0
_s0.dont_write_bytecode = True
import io, json, os, shutil, sys, tempfile, unittest
from contextlib import redirect_stdout
HERE = os.path.dirname(os.path.abspath(__file__)); PF = os.path.dirname(HERE)
sys.path.insert(0, PF); sys.path.insert(0, HERE)
import mkstub, pf_stage
L = "/home/dan/clone-of-d/pancake-box/leads-test"


class LintHook(unittest.TestCase):
    def test_phantom_spec_fails_clean_spec_passes(self):
        d = tempfile.mkdtemp(prefix="pfl-")
        try:
            mkstub.build(d, "fixed")
            for wt in ("dev27wt", "pos27wt"):
                open(os.path.join(d, wt, "tools/pancake/spec_lint.py"), "w", newline="\n").write(
                    "import sys, glob, json\nfor f in glob.glob(sys.argv[sys.argv.index('--dir') + 1] + '/*.json'):\n    if 'PHANTOM' in open(f).read():\n        print('PHANTOM-ENV STRATA_X in ' + f); sys.exit(1)\nsys.exit(0)\n")
            os.makedirs(os.path.join(d, "syn", "specs"))
            open(os.path.join(d, "syn", "ok.sh"), "w", newline="\n").write("echo hi\n")
            for name, env in (("zzp", {"PHANTOM": "1"}), ("zzc", {"STRATA_OK": "1"})):
                json.dump({"base": "configs/pancake/flashnext-iq2_xs-v0223-stock-hip.json", "arms": {"a": {"exe": L + "/build-pos27-102/strata", "env": dict(env, STRATA_ROCM_ROOT="/opt/rocm/core-10.2")}}}, open(os.path.join(d, "syn", "specs", name + ".json"), "w"))
            res = {}
            for name in ("zzp", "zzc"):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    pf_stage.main(["--d", d, "--free-gib", "99", "--stages", os.path.join(d, "stages.txt"), "--line", "zz-%s|1|sh %s/syn/ok.sh %s" % (name, L, name)])
                res[name] = buf.getvalue()
            self.assertIn("FAIL zz-zzp", res["zzp"])
            self.assertIn("spec_lint: PHANTOM-ENV", res["zzp"])
            self.assertIn("PASS zz-zzc", res["zzc"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
