#!/usr/bin/env python3
# pfcmp_hold.py [--dry-run]: HOLD the five stages replaced by the one-run comparison (pf27cfo pf27klo pf27cfq pf27tgo pf27tgq): the full lines move to stages.held.txt behind a
# '# held 2026-12-06 owner (one-run comparison replaces them)' comment line each; nothing is deleted.  Refuses (rc 2, nothing written) when a line is missing / duplicated, has a state marker or is
# the running stage.  Run it under the edit lock hl/stages.lock (pfcmp_install.sh does).  Backup stages.txt.bak-pfcmphold (never overwritten), atomic replace.
import os, shutil, sys
import os as _o; D = _o.environ.get("PFCMP_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ST = D + "/stages.txt"; HELD = D + "/stages.held.txt"; BK = ST + ".bak-pfcmphold"
NAMES = ["pf27cfo", "pf27klo", "pf27cfq", "pf27tgo", "pf27tgq"]
COMMENT = "# held 2026-12-06 owner (one-run comparison replaces them)"
dry = "--dry-run" in sys.argv
if os.path.exists(BK) and not dry:
    print("REFUSED: backup exists", BK); sys.exit(2)
run = ""
for l in open(D + "/run.log", errors="replace"):
    if " START " in l: run = l.split()[-1]
    elif " END " in l or " FAIL " in l: run = ""
raw = open(ST, encoding="utf-8", newline="").read()
if "\r" in raw:
    print("REFUSED: CR in stages.txt"); sys.exit(2)
L = raw.split("\n")
if L[-1] == "": L = L[:-1]
moved, out = [], []
for l in L:
    nm = l.split("|", 1)[0]
    if nm in NAMES and l.strip() and not l.startswith("#"):
        if nm == run:
            print("REFUSED: %s is running" % nm); sys.exit(2)
        bad = [s for s in ("done", "failed") if os.path.exists("%s/state/%s.%s" % (D, nm, s))]
        if bad:
            print("REFUSED: %s has a state marker %s" % (nm, bad)); sys.exit(2)
        moved.append((nm, l))
    else:
        out.append(l)
got = [n for n, _ in moved]
if sorted(got) != sorted(NAMES):
    print("REFUSED: found %s, expected exactly %s" % (got, NAMES)); sys.exit(2)
print("%s: %d line(s) would move to stages.held.txt: %s" % ("DRY RUN" if dry else "HOLD", len(moved), " ".join(got)))
if dry:
    sys.exit(0)
shutil.copyfile(ST, BK)
held = open(HELD, encoding="utf-8", newline="").read() if os.path.exists(HELD) else ""
pre = "" if (not held or held.endswith("\n")) else "\n"
with open(HELD, "a", encoding="utf-8", newline="\n") as f:
    f.write(pre)
    for nm, l in moved:
        f.write("%s\n%s\n" % (COMMENT, l))
tmp = ST + ".tmp-pfcmphold"
open(tmp, "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
os.replace(tmp, ST)
chk = open(ST, encoding="utf-8").read().split("\n")[:-1]
if chk != out:
    shutil.copyfile(BK, ST); print("REFUSED (restored): the file after the write differs from the plan"); sys.exit(2)
print("HELD %d stage(s); backup %s" % (len(moved), BK))
