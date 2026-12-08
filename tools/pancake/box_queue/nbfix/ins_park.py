#!/usr/bin/env python3
# insert two stages: nbpark-q20-early after nbmake-dev27 (frees 37.6 GB nvme before the dev27 10.2 build: floor 25 GiB), nbtlret2 after nbtlret (copy the shard back before the Q2_0 confirm).  backup stages.txt.bak-park, atomic, no running line touched.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-park"
SH = "/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
PARK = "nbpark-q20-early|1|HDDPARK_REUSE=1 sh %s/q20/hddpark.sh %s" % (D, SH)
RET2 = "nbtlret2|5|sh %s/q20/q20ret.sh" % D
if "--undo" in sys.argv:
    shutil.copyfile(BK, ST + ".tmp"); os.replace(ST + ".tmp", ST); print("undone"); sys.exit(0)
cur = [l.rstrip("\n") for l in open(ST, encoding="utf-8")]
names = [l.split("|")[0] for l in cur]
for n in ("nbmake-dev27", "nbtlret"):
    assert n in names, n
assert "nbpark-q20-early" not in names and "nbtlret2" not in names
for n in ("nbmake-dev27", "nbtlret"):
    assert not os.path.exists("%s/state/%s.failed" % (D, n)) or n == "nbtlret"
out = []
for l in cur:
    out.append(l)
    n = l.split("|")[0]
    if n == "nbmake-dev27": out.append(PARK)
    if n == "nbtlret": out.append(RET2)
if os.path.exists(BK): sys.exit("backup exists")
shutil.copyfile(ST, BK)
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("inserted; lines", len(cur), "->", len(out))
