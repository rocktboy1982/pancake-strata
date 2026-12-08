#!/usr/bin/env python3
# owner click 2026-12-07: HOLD rcnr-iq2xs2, nbmemfix-rc6, rcnr-iq3s2, rcreceipt2 (replaced by the very small rcsm-* test + rcreceipt3).  Pattern of hl/hold_dg.py.
# Moves the lines to stages.held.txt (nothing deleted); refuses a running or marked line (state/NAME.done|failed) and skips it; idempotent; atomic; backup stages.txt.bak-rcsm1207.
# Run under hl/stages.lock (hold_rcsm.sh does).   --undo: puts the held lines back at their old place from the backup, refused if any marked line differs.
import os, shutil, sys, time
D = os.environ.get("HOLD_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ST = D + "/stages.txt"; HELD = D + "/stages.held.txt"; BK = ST + ".bak-rcsm1207"
NAMES = ["rcnr-iq2xs2", "nbmemfix-rc6", "rcnr-iq3s2", "rcreceipt2"]
def running():
    run = ""
    for l in open(D + "/run.log", errors="replace"):
        p = l.split()
        if " START " in l: run = p[-1]
        elif " END " in l or " FAIL " in l: run = ""
    return run
def marked(nm): return any(os.path.exists("%s/state/%s.%s" % (D, nm, s)) for s in ("done", "failed"))
if "--undo" in sys.argv:
    if not os.path.exists(BK): sys.exit("no backup")
    cur = open(ST, encoding="utf-8").read().split("\n")[:-1]; old = open(BK, encoding="utf-8").read().split("\n")[:-1]
    new_names = [l.split("|", 1)[0] for l in cur]
    for l in old:
        nm = l.split("|", 1)[0]
        if nm not in NAMES and marked(nm) and l not in cur: sys.exit("refused: marked line differs: " + nm)
    back = [l for l in old if l.split("|", 1)[0] in NAMES and l.split("|", 1)[0] not in new_names]
    if len(back) != len([n for n in NAMES if n not in new_names]): sys.exit("refused: held lines not all in the backup")
    # rebuild: current file order, re-inserting each held line right after its predecessor in the backup
    res = list(cur)
    for i, l in enumerate(old):
        nm = l.split("|", 1)[0]
        if nm in NAMES and nm not in new_names:
            prev = old[i - 1].split("|", 1)[0] if i else None
            pos = ([x.split("|", 1)[0] for x in res].index(prev) + 1) if prev in [x.split("|", 1)[0] for x in res] else len(res)
            res.insert(pos, l)
    open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(res) + "\n"); os.replace(ST + ".tmp", ST)
    print("undo: restored", " ".join(n for n in NAMES if n not in new_names)); sys.exit(0)
if os.path.exists(BK): sys.exit("backup exists (already run? use --undo)")
run = running()
L = open(ST, encoding="utf-8").read().split("\n")[:-1]
out = []; moved = []; stamp = time.strftime("%Y-%m-%d %H:%M:%S")
for l in L:
    nm = l.split("|", 1)[0]
    if nm in NAMES:
        if nm == run or marked(nm): print("SKIP (running or marked):", nm); out.append(l); continue
        moved.append((nm, l))
    else: out.append(l)
shutil.copyfile(ST, BK)
with open(HELD, "a", encoding="utf-8", newline="\n") as f:
    for nm, l in moved: f.write("# held %s owner click: replaced by the very small rcsm-* test\n%s\n" % (stamp, l))
open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
print("held %d stage(s): %s" % (len(moved), " ".join(n for n, _ in moved)))
