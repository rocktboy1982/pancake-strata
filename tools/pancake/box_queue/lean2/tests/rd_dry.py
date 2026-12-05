"""rd_dry.py - runs the box's rd_patch.py (nb102 variant) on the PC against a mirror: os.symlink -> copy (Windows has no symlink privilege).  usage: python rd_dry.py MIRROR STAGE 'CHAIN with the literal box D' SUBST... ; prints the report head and the patched command."""
import os, runpy, shutil, sys
BOXD = "/home/dan/clone-of-d/pancake-box/leads-test"
M, stage, chain = sys.argv[1], sys.argv[2], sys.argv[3]
substs = sys.argv[4:]
_made = set()
def _sym(s, d):
    shutil.copyfile(s, d)
    _made.add(os.path.normpath(d))
os.symlink = _sym
_real_islink = os.path.islink
os.path.islink = lambda p: os.path.normpath(p) in _made or _real_islink(p)
rd = M + "/rd/" + stage
shutil.rmtree(rd, ignore_errors=True)
os.makedirs(M + "/rd", exist_ok=True)
out = rd + ".cmd.txt"
rep = rd + ".report.txt"
argv = [M + "/nb102/rd_patch.py", "--d", M, "--tag", "dev27-102", "--rd", rd, "--cmd", chain.replace(BOXD, M), "--out-cmd", out, "--report", rep]
for s in substs:
    argv += ["--subst", s]
sys.argv = argv
try:
    runpy.run_path(argv[0], run_name="__main__")
except SystemExit as e:
    print("rd_patch exit", e.code)
print("PATCHED COMMAND:", open(out).read().replace(M, "$D"))
print("REPORT HEAD:")
print("\n".join(l.replace(M, "$D") for l in open(rep).read().split("\n")[:25]))
