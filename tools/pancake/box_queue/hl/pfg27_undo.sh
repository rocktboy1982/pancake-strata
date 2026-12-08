#!/bin/sh
# pfg27_undo.sh [--only NAME,NAME] [--apply] : removes ONLY the stage lines inserted 2026-12-06 for the prefill confirm + quality package (pf27cfo pf27klo pf27cf64 pf27cfq pf27klq pf27tgo pf27tgq)
# from stages.txt (or just the --only names), leaving every other line (also lines added later by others) byte-identical.  Without --apply it only lists.  Lines with a state marker are refused.
# Backup stages.txt.bak-pfg27undo-<time>; atomic replace.  Placed files (pf27/pf27_gate.sh pf_kl.py pf_proof.py specs/) stay: harmless without the lines.
python3 - "$@" <<'PY'
import os, sys, time
D = "/home/dan/clone-of-d/pancake-box/leads-test"
names = "pf27cfo pf27klo pf27cf64 pf27cfq pf27klq pf27tgo pf27tgq".split()
argv = sys.argv[1:]
if "--only" in argv:
    sel = argv[argv.index("--only") + 1].split(",")
    bad = [n for n in sel if n not in names]
    if bad:
        print("REFUSED: not one of ours:", bad); sys.exit(2)
    names = sel
apply = "--apply" in argv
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
    bk = "%s/stages.txt.bak-pfg27undo-%s" % (D, time.strftime("%H%M%S"))
    open(bk, "w", encoding="utf-8", newline="").write(src)
    tmp = D + "/stages.txt.tmp.pfg27"
    open(tmp, "w", encoding="utf-8", newline="").write("\n".join(keep))
    os.replace(tmp, D + "/stages.txt")
    print("REMOVED; backup", bk)
PY
