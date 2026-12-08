#!/usr/bin/env python3
# insert stage nbmovemfh before nbtlret2; rename the markers of nbtlret2 / nbtl-q20-speed (.failed: space refusal / no shard) and nbtlpark (.done: it ran as a no-op) so they rerun in order. backup stages.txt.bak-mfh, atomic.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-mfh"
LINE = "nbmovemfh|1|sh %s/hl/move_mfh.sh" % D
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
assert "nbtlret2" in names and "nbmovemfh" not in names
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
out = []
for l in cur:
    if l.split("|")[0] == "nbtlret2": out.append(LINE)
    out.append(l)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
for n, ext in (("nbtlret2", "failed"), ("nbtl-q20-speed", "failed"), ("nbtlpark", "done")):
    p = "%s/state/%s.%s" % (D, n, ext)
    if os.path.exists(p): os.rename(p, p + ".space-fix-20261205"); print("renamed", p)
print("inserted nbmovemfh before nbtlret2")
