#!/bin/sh
# pfcmp_undo.sh [--apply]: UNDO of pfcmp_install.sh: removes the four new lines from stages.txt and moves the five held lines back (to the position of the old pf27 block, before nbmake-mq27w-102).
# Only these lines move; every other line stays byte-identical.  Without --apply it only lists.  Edit lock hl/stages.lock.  Backup stages.txt.bak-pfcmpundo-<time>.
D=${PFCMP_D:-/home/dan/clone-of-d/pancake-box/leads-test}
cd $D || exit 2
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 30 ] && { echo "LOCK BUSY"; exit 3; }; sleep 30; done
trap 'rmdir hl/stages.lock' EXIT
python3 - "$@" <<'PY'
import os, sys, time
import os as _o; D = _o.environ.get("PFCMP_D", "/home/dan/clone-of-d/pancake-box/leads-test")
NEW = ["nbmemfix-cmpo", "pf27cmpo", "nbmemfix-cmpq", "pf27cmpq"]
OLD = ["pf27cfo", "pf27klo", "pf27cfq", "pf27tgo", "pf27tgq"]
apply = "--apply" in sys.argv
st = open(D + "/stages.txt", encoding="utf-8", newline="").read().split("\n")
if st[-1] == "": st = st[:-1]
held = open(D + "/stages.held.txt", encoding="utf-8", newline="").read().split("\n")
if held[-1] == "": held = held[:-1]
for n in NEW + OLD:
    if any(os.path.exists("%s/state/%s.%s" % (D, n, s)) for s in ("done", "failed")):
        print("REFUSED: %s has a state marker" % n); sys.exit(2)
old_lines = {}
for i, l in enumerate(held):
    nm = l.split("|", 1)[0]
    if nm in OLD and i > 0 and held[i - 1].startswith("# held 2026-12-06 owner (one-run comparison replaces them)"):
        old_lines[nm] = (i, l)
if sorted(old_lines) != sorted(OLD):
    print("REFUSED: held file has %s, expected %s" % (sorted(old_lines), sorted(OLD))); sys.exit(2)
out, placed = [], False
for l in st:
    nm = l.split("|", 1)[0]
    if nm in NEW:
        if not placed:
            out += [old_lines[n][1] for n in OLD]; placed = True
        continue
    out.append(l)
print("would remove %s and re-queue %s at the position of the first new line" % (NEW, OLD))
if apply:
    drop = {i for i, _ in old_lines.values()} | {i - 1 for i, _ in old_lines.values()}
    nh = [l for i, l in enumerate(held) if i not in drop]
    bk = "%s/stages.txt.bak-pfcmpundo-%s" % (D, time.strftime("%H%M%S"))
    open(bk, "w", encoding="utf-8", newline="\n").write("\n".join(st) + "\n")
    open(D + "/stages.held.txt.bak-pfcmpundo-" + time.strftime("%H%M%S"), "w", encoding="utf-8", newline="\n").write("\n".join(held) + "\n")
    open(D + "/stages.txt.tmp-pfcmpundo", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(D + "/stages.txt.tmp-pfcmpundo", D + "/stages.txt")
    open(D + "/stages.held.txt.tmp-pfcmpundo", "w", encoding="utf-8", newline="\n").write("\n".join(nh) + "\n"); os.replace(D + "/stages.held.txt.tmp-pfcmpundo", D + "/stages.held.txt")
    print("DONE; backups", bk)
PY
