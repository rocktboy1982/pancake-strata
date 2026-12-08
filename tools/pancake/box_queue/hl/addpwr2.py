#!/usr/bin/env python3
# nbs1-pwr2: second independent ABBA of the GPU power profile (same s1_pwr.sh: it applies COMPUTE through the root helper; q2hpwr's pwr arms were INERT: the switch is a launcher step, the harness never applied it). New name, insert after q2hprof, backup stages.txt.bak-pwr2, atomic.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-pwr2"
if os.path.exists(BK): sys.exit("backup exists")
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
names = [l.split("|")[0] for l in L]
assert "nbs1-pwr2" not in names and "q2hprof" in names
old = [l for l in L if l.split("|")[0] == "nbs1-pwr"][0]
a, q, c = old.split("|", 2)
new = "nbs1-pwr2|%s|%s" % (q, c.replace("RD_STAGE=nbs1-pwr ", "RD_STAGE=nbs1-pwr2 "))
assert "RD_STAGE=nbs1-pwr2" in new
i = names.index("q2hprof")
shutil.copyfile(ST, BK)
L = L[:i + 1] + [new] + L[i + 1:]
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted after q2hprof:", new[:200])
