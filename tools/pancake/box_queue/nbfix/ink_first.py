#!/usr/bin/env python3
# owner 2026-12-05 ('go thru all so I can release the pancake to main'): bring the POSITIVES Inkling verification (nbposinkbin, nbpos-ink-unpark, nbposinksmoke, nbposinkscreen) forward to right after the running stage nbft-iq2-d1: they gate the promotion of the Inkling members that are in positives-v0227. The park (nbink-park) stays at the end of the Inkling window. backup stages.txt.bak-inkfirst, atomic; pending lines only.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-inkfirst"
M = ["nbposinkbin", "nbpos-ink-unpark", "nbposinksmoke", "nbposinkscreen"]; AFTER = "nbft-iq2-d1"
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
for n in M + [AFTER]: assert names.count(n) == 1, n
for n in M: assert not os.path.exists("%s/state/%s.done" % (D, n)) and not os.path.exists("%s/state/%s.failed" % (D, n)), n
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
mv = [l for l in cur if l.split("|")[0] in M]; rest = [l for l in cur if l.split("|")[0] not in M]
out = []
for l in rest:
    out.append(l)
    if l.split("|")[0] == AFTER: out.extend(mv)
assert len(out) == len(cur)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("moved", [l.split("|")[0] for l in mv], "after", AFTER)
