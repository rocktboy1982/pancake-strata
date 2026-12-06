#!/usr/bin/env python3
# d1r_hold.py [--dry-run | --undo]   (owner click 2026-12-06: REDUCE nbft-q4-d1)  Runs INSIDE the edit lock (hl/stages.lock), called by d1r_install.sh / d1r_undo.sh; never takes the lock itself.
#   default : move the line of nbft-q4-d1 to stages.held.txt under '# held 2026-12-06 owner click: reduced copy nbft-q4-d1r replaces it' (nothing deleted).  Refuses when nbft-q4-d1r is not in
#             stages.txt (insert first, hold second), when nbft-q4-d1 is the running stage or has a done / failed marker, or when the backup stages.txt.bak-d1rhold exists.  Atomic, one line removed.
#   --undo  : UNDO of the hold: put the held line back into stages.txt right after nbft-q4-p2 (its old neighbour; insert-only), and move the nbft-q4-d1r line to stages.held.txt
#             (refuses when nbft-q4-d1r is running / marked), a '# undone' note is appended to stages.held.txt.  Backup stages.txt.bak-d1rundo.
import os, shutil, sys, time
D = os.environ.get("PF_D", "/home/dan/clone-of-d/pancake-box/leads-test")
ST, HELD = D + "/stages.txt", D + "/stages.held.txt"
OLD, NEW, AFTER = "nbft-q4-d1", "nbft-q4-d1r", "nbft-q4-p2"
MARK = "# held 2026-12-06 owner click: reduced copy nbft-q4-d1r replaces it"
dry = "--dry-run" in sys.argv
undo = "--undo" in sys.argv
BK = ST + (".bak-d1rundo" if undo else ".bak-d1rhold")


def running():
    run = ""
    for l in open(D + "/run.log", errors="replace"):
        if " START " in l:
            run = l.split()[-1]
        elif " END " in l or " FAIL " in l:
            run = ""
    return run


def marked(n):
    return any(os.path.exists("%s/state/%s.%s" % (D, n, s)) for s in ("done", "failed"))


def nm(l):
    return l.split("|", 1)[0]


def stages():
    raw = open(ST, "rb").read()
    if b"\r" in raw:
        sys.exit("stages.txt has CR characters: not touching it")
    return raw.decode("utf-8").split("\n")[:-1]


def write(lines):
    if os.path.exists(BK):
        sys.exit("backup %s exists: not overwriting" % BK)
    shutil.copyfile(ST, BK)
    open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    os.replace(ST + ".tmp", ST)


L = stages()
real = [l for l in L if l.strip() and not l.startswith("#")]
if not undo:
    if NEW not in [nm(l) for l in real]:
        sys.exit("REFUSED: %s is not in stages.txt yet (insert first)" % NEW)
    old = [l for l in real if nm(l) == OLD]
    if len(old) != 1:
        sys.exit("REFUSED: %s found %d time(s) in stages.txt" % (OLD, len(old)))
    if running() == OLD or marked(OLD):
        sys.exit("REFUSED: %s is running or marked" % OLD)
    print("hold plan: move to stages.held.txt:", old[0][:100])
    if dry:
        print("DRY RUN: nothing written."); sys.exit(0)
    out = [l for l in L if l != old[0]]
    assert len(out) == len(L) - 1
    write(out)
    with open(HELD, "a", encoding="utf-8", newline="\n") as f:
        f.write("%s\n%s\n" % (MARK, old[0]))
    print("held 1 stage: %s (backup %s)" % (OLD, BK))
else:
    held = open(HELD, encoding="utf-8").read().split("\n")
    i = max((k for k, l in enumerate(held) if l == MARK), default=None)
    if i is None or i + 1 >= len(held) or nm(held[i + 1]) != OLD:
        sys.exit("REFUSED: the held record of %s is not in stages.held.txt" % OLD)
    old = held[i + 1]
    if OLD in [nm(l) for l in real]:
        sys.exit("REFUSED: %s is already in stages.txt" % OLD)
    if AFTER not in [nm(l) for l in real]:
        sys.exit("REFUSED: %s is not in stages.txt" % AFTER)
    new = [l for l in real if nm(l) == NEW]
    if new and (running() == NEW or marked(NEW)):
        sys.exit("REFUSED: %s is running or marked" % NEW)
    pos = max(k for k, l in enumerate(L) if l.strip() and not l.startswith("#") and nm(l) == AFTER) + 1
    out = L[:pos] + [old] + L[pos:]
    out = [l for l in out if not (new and l == new[0])]
    print("undo plan: re-insert %s after %s%s" % (OLD, AFTER, ("; move %s to stages.held.txt" % NEW) if new else ""))
    if dry:
        print("DRY RUN: nothing written."); sys.exit(0)
    write(out)
    with open(HELD, "a", encoding="utf-8", newline="\n") as f:
        f.write("# undone %s: %s re-queued after %s (hold of 2026-12-06 reverted); the held record above is kept\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), OLD, AFTER))
        if new:
            f.write("# held %s undo of the d1r reduction: %s replaced by the full %s\n%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), NEW, OLD, new[0]))
    print("undone (backup %s)" % BK)
