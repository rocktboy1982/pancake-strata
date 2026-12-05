#!/usr/bin/env python3
# move the five q4 stages (appended at the end) to right after nbtlpark; backup stages.txt.bak-q4pos; atomic; no marker/running line touched.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-q4pos"
if "--undo" in sys.argv:
    shutil.copyfile(BK, ST + ".tmp"); os.replace(ST + ".tmp", ST); print("undone"); sys.exit(0)
Q = ["q4dl", "q4make", "q4prep", "q4proof", "q4base"]
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
for n in Q + ["nbtlpark"]: assert names.count(n) == 1, n
for n in Q: assert not os.path.exists("%s/state/%s.done" % (D, n)) and not os.path.exists("%s/state/%s.failed" % (D, n)), n
mv = [l for l in cur if l.split("|")[0] in Q]
rest = [l for l in cur if l.split("|")[0] not in Q]
out = []
for l in rest:
    out.append(l)
    if l.split("|")[0] == "nbtlpark": out.extend(mv)
assert len(out) == len(cur)
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("moved", [l.split("|")[0] for l in mv], "after nbtlpark")
