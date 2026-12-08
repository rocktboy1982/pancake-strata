#!/usr/bin/env python3
# nbs1-pwr2 failed rc 2 in 3 s (results/s1pwrA1.jsonl already has content). New names: nbs1-pwr3mv (moves the old s1pwr result files aside) + nbs1-pwr3 (the second ABBA), inserted after pf27orn. backup stages.txt.bak-pwr3
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-pwr3"
if os.path.exists(BK): sys.exit("backup exists")
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
names = [l.split("|")[0] for l in L]
assert "nbs1-pwr3" not in names and "pf27orn" in names
old = [l for l in L if l.split("|")[0] == "nbs1-pwr"][0]
a, q, c = old.split("|", 2)
mv = "nbs1-pwr3mv|1|sh %s/hl/mvpwr.sh" % D
new = "nbs1-pwr3|%s|%s" % (q, c.replace("RD_STAGE=nbs1-pwr ", "RD_STAGE=nbs1-pwr3 "))
assert "RD_STAGE=nbs1-pwr3" in new
i = names.index("pf27orn")
shutil.copyfile(ST, BK)
L = L[:i + 1] + [mv, new] + L[i + 1:]
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted after pf27orn: nbs1-pwr3mv, nbs1-pwr3")
