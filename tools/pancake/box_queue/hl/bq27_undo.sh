#!/bin/sh
# bq27_undo.sh [--apply] : removes ONLY the 13 stage lines inserted by the box-queue agent 2026-12-06 (q2hmk q2hpwr q2hlook q2hprof nbmake-pf27-102 pf27orn pf27fa pf27tim nbmake-kn27-102 kn27rb q4xmk nbmake-q4x-102 q4xnan q4xple)
# from stages.txt, leaving every other line (also lines added later by others) byte-identical.  Without --apply it only lists what it would remove.  Lines that already have a state marker are refused.
# Backup stages.txt.bak-bq27undo-<time>; atomic replace.  Placed files (q2h27 pf27 q4h27 bq27 nb102/*_x* nb102x nb/*.bundle) stay: harmless without the lines.
D=/home/dan/clone-of-d/pancake-box/leads-test
python3 - "$@" <<'PY'
import os, sys, time
D = "/home/dan/clone-of-d/pancake-box/leads-test"
names = "q2hmk q2hpwr q2hlook q2hprof nbmake-pf27-102 pf27orn pf27fa pf27tim nbmake-kn27-102 kn27rb q4xmk nbmake-q4x-102 q4xnan q4xple".split()
apply = "--apply" in sys.argv[1:]
src = open(D + "/stages.txt", encoding="utf-8", newline="").read()
keep, drop = [], []
for ln in src.split("\n"):
    nm = ln.split("|", 1)[0]
    if nm in names:
        if any(os.path.exists("%s/state/%s.%s" % (D, nm, s)) for s in ("done", "failed")):
            print("REFUSED: %s has a state marker" % nm); sys.exit(2)
        drop.append(nm)
    else:
        keep.append(ln)
print("would remove %d line(s): %s" % (len(drop), " ".join(drop)))
if apply:
    bk = "%s/stages.txt.bak-bq27undo-%s" % (D, time.strftime("%H%M%S"))
    open(bk, "w", encoding="utf-8", newline="").write(src)
    tmp = D + "/stages.txt.tmp.bq27"
    open(tmp, "w", encoding="utf-8", newline="").write("\n".join(keep))
    os.replace(tmp, D + "/stages.txt")
    print("REMOVED; backup", bk)
PY
