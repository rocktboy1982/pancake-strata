#!/bin/sh
# d1r_install.sh [--dry-run|--apply]: ONE locked step (owner click 2026-12-06: REDUCE nbft-q4-d1).  Insert nbft-q4-d1r directly AFTER q4dspec (qinstall tag d1r1, backup stages.txt.bak-d1r1,
# preflight inside), then hold the old nbft-q4-d1 (hl/d1r/d1r_hold.py, backup stages.txt.bak-d1rhold).  Edit lock hl/stages.lock: retry every 30 s up to 15 min.  Insert first, hold second: if the hold
# is refused after the insert the insert is undone by a locked removal of just that line (never a whole-file restore: other agents may have edited the queue).
# UNDO afterwards: sh hl/d1r/d1r_undo.sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 2
MODE=${1:---dry-run}
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 30 ] && { echo "LOCK BUSY after 15 min: nothing done"; exit 3; }; sleep 30; done
trap 'rmdir hl/stages.lock' EXIT
LAST=$(grep -v '^#' stages.txt | grep -v '^$' | tail -1 | cut -d'|' -f1)
echo "last real stage: $LAST"
if [ "$MODE" = "--dry-run" ]; then
  python3 pf/qinstall.py --tag d1r1 --lines hl/d1r/d1r_lines.txt --expect-last "$LAST" --after q4dspec --dry-run || exit $?
  echo "(hold is a dry run only after the insert exists: plan = move the nbft-q4-d1 line to stages.held.txt)"; exit 0
fi
[ "$MODE" = "--apply" ] || { echo "usage: $0 --dry-run|--apply"; exit 2; }
python3 pf/qinstall.py --tag d1r1 --lines hl/d1r/d1r_lines.txt --expect-last "$LAST" --after q4dspec || { echo "INSTALL REFUSED: nothing changed"; exit 4; }
if ! python3 hl/d1r/d1r_hold.py; then
  echo "HOLD REFUSED after the insert: removing just the inserted line"
  python3 - <<'PYEOF'
import os, shutil
st = "stages.txt"
L = open(st).read().split("\n")[:-1]
out = [l for l in L if l.split("|", 1)[0] != "nbft-q4-d1r"]
shutil.copyfile(st, st + ".bak-d1rrevert"); open(st + ".tmp", "w", newline="\n").write("\n".join(out) + "\n"); os.replace(st + ".tmp", st); print("insert removed")
PYEOF
  exit 5
fi
wc -l < stages.txt
grep -n -E '^(q4dfp8|q4dspec|nbft-q4-d1r|nbft-q4-d1|q4dminp|nbft-q4-p2|nbft-q4-p1)\|' stages.txt | cut -c1-90
