#!/bin/sh
# gdnprobe.sh: READ-ONLY. counts strings in the box engine binaries (grep only; starts nothing). PC 2026-12-04.
D=/home/dan/clone-of-d/pancake-box/leads-test
for b in build-p24 build-dm build-q20 build-dev; do
  x=$D/$b/strata
  [ -f "$x" ] || { echo "$b: no binary"; continue; }
  echo "$b: $(ls -l --time-style=+%F_%T "$x" | awk '{print $5, $6}')"
  for s in "STRATA_GDN_CHUNKED" "pf.gdn.rec.wmma_chunked" "STRATA_DISPATCH_REPORT" "pf.gdn.rec.cols_pipe" "STRATA_GDN_CHUNKED_MIN"; do
    echo "   '$s' matches=$(grep -a -c -F -- "$s" "$x")"
  done
done
echo "--- specs/harness"
ls $D/p24wt/tools/pancake/dispatch_report.py $D/p24wt/tools/pancake/dispatch_expect.json 2>&1
grep -c "wmma_chunked" $D/p24wt/tools/pancake/dispatch_expect.json 2>&1
git -C $D/p24wt log --oneline -1 2>&1
ls $D/hl | head -3
df -BG --output=avail /home/dan/clone-of-d | tail -1
