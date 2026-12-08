#!/usr/bin/env python3
# 4th attempt of the Q2_0 token-forcing gate: lib fixed, table env still 100401 (10.0). py102 now also repoints STRATA_HIPBLASLT_TUNING to the 10.2 table. New stages after gp-kvg-orn: gp-q20ret3, gp-q20-qg3, gp-mf-e, gp-q20park3. backup stages.txt.bak-q20c
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-q20c"
if os.path.exists(BK): sys.exit("backup exists")
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
names = [l.split("|")[0] for l in L]
for n in ("gp-q20-qg3", "gp-q20ret3", "gp-q20park3", "gp-mf-e"): assert n not in names, n
byn = {l.split("|")[0]: l for l in L}
def ren(l, old, new):
    a, q, c = l.split("|", 2); assert a == old; return "%s|%s|%s" % (new, q, c)
qg3 = ren(byn["gp-q20-qg2"], "gp-q20-qg2", "gp-q20-qg3").replace("wbg-q20-qg=gp-q20-qg2;", "wbg-q20-qg=gp-q20-qg3;").replace("RD_STAGE=gp-q20-qg2 ", "RD_STAGE=gp-q20-qg3 ")
assert "RD_STAGE=gp-q20-qg3" in qg3 and "qg=gp-q20-qg3;" in qg3
new = [ren(byn["gp-q20ret2"], "gp-q20ret2", "gp-q20ret3"), qg3, ren(byn["gp-mf-d"], "gp-mf-d", "gp-mf-e"), ren(byn["gp-q20park2"], "gp-q20park2", "gp-q20park3")]
i = names.index("gp-kvg-orn")
shutil.copyfile(ST, BK)
L = L[:i + 1] + new + L[i + 1:]
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted after gp-kvg-orn:", [x.split("|")[0] for x in new])
