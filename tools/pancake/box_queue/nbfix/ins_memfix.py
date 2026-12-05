#!/usr/bin/env python3
# insert nbmemfix-a before nbtrio-iq2xs and nbmemfix-b before nbtl-q20-speed; rename the trio .failed marker so it reruns. backup stages.txt.bak-memfix, atomic.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-memfix"
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
assert "nbtrio-iq2xs" in names and "nbtl-q20-speed" in names and "nbmemfix-a" not in names
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
out = []
for l in cur:
    n = l.split("|")[0]
    if n == "nbtrio-iq2xs": out.append("nbmemfix-a|1|sh %s/hl/memfix.sh" % D)
    if n == "nbtl-q20-speed": out.append("nbmemfix-b|1|sh %s/hl/memfix.sh" % D)
    out.append(l)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
p = D + "/state/nbtrio-iq2xs.failed"
if os.path.exists(p): os.rename(p, p + ".server-died-memory-0914"); print("renamed trio marker")
print("inserted nbmemfix-a/b")
