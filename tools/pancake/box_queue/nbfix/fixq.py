#!/usr/bin/env python3
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-q102"
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK); n = 0; out = []
for l in open(ST, encoding="utf-8").read().split("\n")[:-1]:
    if l.split("|")[0] == "gp-q20-qg":
        l = l.replace(D + "/env-pos27-102.sh", D + "/env-pos27-102q.sh"); n += 1
    out.append(l)
assert n == 1
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST); print("edited")
