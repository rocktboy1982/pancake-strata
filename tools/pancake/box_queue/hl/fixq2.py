#!/usr/bin/env python3
# gp-q20-qg (rerun with the lib_dirs fix) failed rc 2 in 1 s: 'Q2_0 shard missing or a symlink' (gp-q20park had re-parked it at 19:51). Insert NEW-named stages after gp-kvg-q6: return (gp-q20ret2), gate rerun (gp-q20-qg2: copy of the qg line, new label), memfix, park (gp-q20park2). backup stages.txt.bak-q20b
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-q20b"
if os.path.exists(BK): sys.exit("backup exists")
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
names = [l.split("|")[0] for l in L]
for n in ("gp-q20-qg2", "gp-q20ret2", "gp-q20park2", "gp-mf-d"):
    assert n not in names, n
byn = {l.split("|")[0]: l for l in L}
ret, qg, park, mf = byn["gp-q20ret"], byn["gp-q20-qg"], byn["gp-q20park"], byn["gp-mf-c"]
def ren(l, old, new):
    a, q, c = l.split("|", 2); assert a == old; return "%s|%s|%s" % (new, q, c)
qg2 = ren(qg, "gp-q20-qg", "gp-q20-qg2").replace("wbg-q20-qg=gp-q20-qg;", "wbg-q20-qg=gp-q20-qg2;").replace("RD_STAGE=gp-q20-qg ", "RD_STAGE=gp-q20-qg2 ")
assert "gp-q20-qg2" in qg2 and "RD_STAGE=gp-q20-qg2" in qg2, qg2
new = [ren(ret, "gp-q20ret", "gp-q20ret2"), qg2, ren(mf, "gp-mf-c", "gp-mf-d"), ren(park, "gp-q20park", "gp-q20park2")]
i = names.index("gp-kvg-q6")
shutil.copyfile(ST, BK)
L = L[:i + 1] + new + L[i + 1:]
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted after gp-kvg-q6:", [x.split("|")[0] for x in new])
print(qg2[:260])
