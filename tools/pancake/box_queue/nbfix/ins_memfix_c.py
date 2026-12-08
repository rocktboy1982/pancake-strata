#!/usr/bin/env python3
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-memfixc"
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
assert "nbtrio-iq2xs" in names and "nbmemfix-c" not in names
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
out = []
for l in cur:
    if l.split("|")[0] == "nbtrio-iq2xs": out.append("nbmemfix-c|1|sh %s/hl/memfix.sh" % D)
    out.append(l)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted nbmemfix-c before nbtrio-iq2xs")
