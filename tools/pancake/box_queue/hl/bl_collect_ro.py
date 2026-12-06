# READ-ONLY on results; writes only copies into hl/blcp (flat). Run: python3 bl_collect_ro.py <leads-test dir>
import os, sys, shutil, glob
D = sys.argv[1]
out = os.path.join(D, "hl", "blcp")
os.makedirs(out, exist_ok=True)
tot = 0
def cp(src, cap=None):
    global tot
    try:
        sz = os.path.getsize(src)
    except OSError:
        return
    if cap and sz > cap:
        return
    shutil.copyfile(src, os.path.join(out, os.path.basename(src)))
    tot += sz
for f in ["stages.txt", "stages.held.txt", "run.log"]:
    cp(os.path.join(D, f))
with open(os.path.join(out, "state_ls.txt"), "w") as fh:
    for n in sorted(os.listdir(os.path.join(D, "state"))):
        p = os.path.join(D, "state", n)
        fh.write("%s %d\n" % (n, int(os.path.getmtime(p))))
R = os.path.join(D, "results")
pats = ["*.jsonl", "*.sum.json", "*.summary.txt", "*.exe.sha1", "*.pfverdict.txt", "*.environ", "*.rc", "*.rd-binary.txt"]
for p in pats:
    for f in glob.glob(os.path.join(R, p)):
        cp(f, 2000000)
for f in glob.glob(os.path.join(R, "*.stdout")):
    cp(f, 400000)
# build dir sha info: names of build dirs only
with open(os.path.join(out, "builds_ls.txt"), "w") as fh:
    for n in sorted(os.listdir(D)):
        if n.startswith("build"):
            fh.write(n + "\n")
print("copied bytes", tot)
