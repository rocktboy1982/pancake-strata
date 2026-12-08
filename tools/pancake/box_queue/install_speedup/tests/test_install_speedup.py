"""test_install_speedup.py - install_speedup.py on a STUB copy of the live queue + the real script copies (PC; nothing touches the box).  Run: cd install && python -W ignore -m unittest tests.test_install_speedup"""
import hashlib, os, shutil, subprocess, sys, tempfile, unittest

INST = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PFSRC = os.path.join(os.path.dirname(INST), "preflight")
MIRROR = os.path.join(INST, "mirror")
ROOT = "/home/dan/clone-of-d/pancake-box/leads-test"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="isp-")
        cls.base = os.path.join(cls.tmp, "base")
        def ign(d, names):
            return [n for n in names if n == "__pycache__" or (os.path.isfile(os.path.join(d, n)) and os.path.getsize(os.path.join(d, n)) > 400000)]
        shutil.copytree(MIRROR, cls.base, ignore=ign)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.D = os.path.join(self.tmp, "D")
        shutil.rmtree(self.D, ignore_errors=True)
        shutil.copytree(self.base, self.D, ignore=lambda d, n: [x for x in n if x in ("inkling", "dev27wt", "mrgwt", "pos27wt", "p24wt", "_home")] if d == self.base else [])
        for w in ("inkling", "dev27wt", "mrgwt", "pos27wt", "p24wt", "_home"):          # big read-only parts shared by copy once
            if os.path.isdir(os.path.join(self.base, w)):
                shutil.copytree(os.path.join(self.base, w), os.path.join(self.D, w))
        self.pf = os.path.join(self.D, "pf")
        os.makedirs(os.path.join(self.pf, "lean"), exist_ok=True)
        for f in os.listdir(PFSRC):
            if f.startswith("pf_") or f == "qinstall.py":
                shutil.copy(os.path.join(PFSRC, f), self.pf)
        shutil.copy(os.path.join(INST, "install_speedup.py"), self.pf)
        for f in os.listdir(os.path.join(PFSRC, "lean")):
            if os.path.isfile(os.path.join(PFSRC, "lean", f)):
                shutil.copy(os.path.join(PFSRC, "lean", f), os.path.join(self.pf, "lean"))
        self.st = os.path.join(self.D, "stages.txt")
        self.orig = open(self.st, "rb").read()

    def run_i(self, *args, runlog=None):
        env = dict(os.environ, MSYS_NO_PATHCONV="1")
        last = [l for l in self.orig.decode().split("\n") if l.strip() and not l.startswith("#")][-1].split("|")[0]
        a = [sys.executable, os.path.join(self.pf, "install_speedup.py"), "--d", self.D, "--logical-root", ROOT, "--map", "/home/dan/clone-of-d=" + os.path.join(self.D, "_home"),
             "--free-gib", "73", "--no-lint", "--runlog", runlog or os.path.join(self.D, "run.log")]
        if "--undo" not in args:
            a += ["--expect-last", last]
        r = subprocess.run(a + list(args), capture_output=True, text=True, env=env)
        return r.returncode, r.stdout + r.stderr

    def test_dry_run_writes_nothing(self):
        rc, out = self.run_i("--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(out.count("PLAN  REWRITE"), 9, out)
        self.assertEqual(out.count("PLAN  INSERT"), 4, out)
        self.assertFalse(os.path.exists(self.st + ".bak-lean2"))

    def test_install_then_undo(self):
        rc, out = self.run_i()
        self.assertEqual(rc, 0, out)
        new = open(self.st, "rb").read().decode().split("\n")
        self.assertTrue(os.path.exists(self.st + ".bak-lean2"))
        self.assertEqual(open(self.st + ".bak-lean2", "rb").read(), self.orig)
        names = [l.split("|")[0] for l in new]
        for n in ("pfnoise-ft-iq2xs", "pfnoise-ft-iq3s", "pfnoise-ft-q36q4", "pfnoise-ft-q4"):
            self.assertIn(n, names)
        self.assertEqual(names.index("pfnoise-ft-iq3s") + 1, names.index("nbft-iq3-w"))
        l = [x for x in new if x.startswith("nbft-q4-d1|")][0]
        self.assertIn("|PREREAD=1 sh ", l)
        l = [x for x in new if x.startswith("nbft-iq3-w|")][0]
        self.assertIn("|PREREAD=1 LEAN_BLOCK=4 FT_CAP_S=4200 RD_STAGE=", l)
        # every other line byte-identical, order kept
        oldl = self.orig.decode().split("\n")
        chg = {"nbft-stack-iq2xs", "nbft-iq3-w", "nbft-stack-iq3s", "nbft-q36-d1", "nbft-q36-p1", "nbft-stack-q36q4", "nbft-q4-p2", "nbft-q4-d1", "nbft-q4-p1"}
        keep_old = [x for x in oldl if x.split("|")[0] not in chg]
        keep_new = [x for x in new if x.split("|")[0] not in chg and not x.startswith("pfnoise-")]
        self.assertEqual(keep_old, keep_new)
        for rel, staged in (("ft/ft_run.sh", "ft_run.sh"), ("ft/ft_plan.py", "ft_plan.py"), ("nb102/nb_trio_sum.py", "nb_trio_sum.py")):
            self.assertEqual(sha(os.path.join(self.D, rel)), sha(os.path.join(self.pf, "lean", staged)))
            self.assertTrue(os.path.exists(os.path.join(self.D, rel + ".bak-lean")))
        self.assertNotEqual(sha(os.path.join(self.D, "q4/q4_base.sh")), sha(os.path.join(self.pf, "lean", "q4_base.sh")))   # not swapped without --all-lean
        rc2, out2 = self.run_i()
        self.assertEqual(rc2, 2, out2)                                                   # second install: backup exists
        rc3, out3 = self.run_i("--undo")
        self.assertEqual(rc3, 0, out3)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(sha(os.path.join(self.D, "ft/ft_run.sh")), "40209425e2b851c3ab5c61013c21ec44daafcc766870ac186f4c138df2215ab4")

    def test_wrong_expect_last(self):
        env = dict(os.environ, MSYS_NO_PATHCONV="1")
        r = subprocess.run([sys.executable, os.path.join(self.pf, "install_speedup.py"), "--d", self.D, "--expect-last", "nope", "--dry-run"], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2, r.stdout)

    def test_running_ft_stage_blocks_file_swap(self):
        rl = os.path.join(self.tmp, "run.log")
        open(rl, "w").write(open(os.path.join(self.D, "run.log")).read() + "2026-12-05 17:00:00 START nbft-q36-d1\n")
        rc, out = self.run_i(runlog=rl)
        self.assertEqual(rc, 2, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)

    def test_preflight_fail_rolls_back(self):
        open(os.path.join(self.D, "state", "pfnoise-ft-q4.done"), "w").close()          # marker clash on an inserted stage = FAIL
        rc, out = self.run_i()
        self.assertEqual(rc, 4, out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)
        self.assertEqual(sha(os.path.join(self.D, "ft/ft_run.sh")), "40209425e2b851c3ab5c61013c21ec44daafcc766870ac186f4c138df2215ab4")
        self.assertFalse(os.path.exists(os.path.join(self.D, "ft/ft_run.sh.bak-lean")))

    def test_changed_live_file_refused(self):
        open(os.path.join(self.D, "ft/ft_plan.py"), "ab").write(b"\n# someone edited\n")
        rc, out = self.run_i()
        self.assertEqual(rc, 2, out)
        self.assertIn("differs from the file the lean copy was built on", out)
        self.assertEqual(open(self.st, "rb").read(), self.orig)

    def test_marked_and_next_pending_are_skipped(self):
        for n in ("nbft-q4-p1",):
            open(os.path.join(self.D, "state", n + ".done"), "w").close()
        rc, out = self.run_i("--dry-run")
        self.assertEqual(rc, 0, out)
        self.assertIn("SKIP     nbft-q4-p1", out)
        self.assertEqual(out.count("PLAN  REWRITE"), 8)

    def test_flash_keep_old(self):
        rc, out = self.run_i("--dry-run", "--flash-keep-old")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PLAN  REWRITE"), 6, out)
        self.assertEqual(out.count("PLAN  INSERT"), 2, out)

    def test_ornith_option(self):
        rc, out = self.run_i("--dry-run", "--with-ornith")
        self.assertEqual(rc, 0, out)
        self.assertEqual(out.count("PLAN  REWRITE"), 11, out)
        self.assertEqual(out.count("PLAN  INSERT"), 5, out)


if __name__ == "__main__":
    unittest.main()
