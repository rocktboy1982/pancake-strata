#!/usr/bin/env python3
# owner click 2026-12-06 (release prep): move the 4 Inkling POSITIVES stages (nbposinkbin, nbpos-ink-unpark, nbposinksmoke, nbposinkscreen) up: remove from their old slot (no markers/not running) and write the lines to hl/mvink_lines.txt for qinstall --after mempol-p2x-iq2xs. backup stages.txt.bak-mvink; atomic.
import os, shutil, sys
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-mvink"
NAMES = ["nbposinkbin", "nbpos-ink-unpark", "nbposinksmoke", "nbposinkscreen"]
if os.path.exists(BK): sys.exit("backup exists")
run = ""
for l in open(D + "/run.log", errors="replace"):
    if " START " in l: run = l.split()[-1]
    elif " END " in l or " FAIL " in l: run = ""
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
keep, moved = [], []
for l in L:
    nm = l.split("|", 1)[0]
    if nm in NAMES:
        if nm == run or any(os.path.exists("%s/state/%s.%s" % (D, nm, s)) for s in ("done", "failed")):
            sys.exit("REFUSED: %s running or marked" % nm)
        moved.append(l)
    else:
        keep.append(l)
assert [m.split("|", 1)[0] for m in moved] == NAMES, [m.split("|", 1)[0] for m in moved]
shutil.copyfile(ST, BK)
open(D + "/hl/mvink_lines.txt", "w", encoding="utf-8", newline="\n").write("\n".join(moved) + "\n")
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n"); os.replace(ST + ".tmp", ST)
print("removed", NAMES)
