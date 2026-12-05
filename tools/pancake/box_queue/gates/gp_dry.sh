#!/bin/sh
# gp_dry.sh - PREFLIGHT of the gate-program stage lines.  RUN ON THE BOX BEFORE gp_queue.py WRITES ANYTHING.  PC-written 2026-12-05, NOT RUN.
# For every gp-* line that goes through the redirect shim it runs the shim in its own --dry-run mode (stage name suffixed -dry, RD_LABEL dropped):
#   the shim writes the patched COPIES under $D/rd/<stage>-dry/ and its report under results/nb/<stage>-dry.rd-*, prints the diff and the patched command, checks `sh -n` on every patched script,
#   and STOPS before any engine start (rc 0 + 'RD_DRYRUN ok').  Nothing is queued, no original is written, no GPU use, no engine.
# What to read in the output (UNVERIFIED until you do): (1) every patched command names build-pos27-102 and no build-q20 / build-p24 / build-dm; (2) for the gp-q20-* lines the labels
#   wbg-q20-qg / wbg-q20-tg / wbg-gates are rewritten to gp-q20-qg / gp-q20-tg / gp-gates in the copies (so the old results and engine logs of 2026-12-04 are never appended to);
#   (3) 'RD_RESIDUE' / 'WARN' lines: none expected.  Then: free disk >= 62 GiB for the Q2_0 window (shard 37.6 GB + 25 GiB floor), Q2_0 shard state, the Q6 / Ornith links.
# Usage: sh gp_dry.sh      (all groups A-D are checked: the lines come from gp_queue.py --print, so the text is exactly what would be queued)
D=/home/dan/clone-of-d/pancake-box/leads-test
PY=${GP_PY:-python3}
OUT=$D/results/gp-dry.txt
: > "$OUT"
say() { echo "$*" | tee -a "$OUT"; }
say "gp_dry $(date "+%F %T")"
$PY "$D/gp/gp_queue.py" --verify 2>&1 | tee -a "$OUT"
$PY "$D/gp/gp_queue.py" --print 2>&1 | grep -v '^#' | while IFS='|' read -r name q cmd; do
  case "$cmd" in
    *rd_run.sh*)
      dcmd=$(echo "$cmd" | sed -e "s#RD_STAGE=$name #RD_STAGE=$name-dry #" -e 's#RD_LABEL=[^ ]* ##' -e 's#rd_run\.sh build-#rd_run.sh --dry-run build-#')
      say "================ $name (dry)"
      say "dry command: $dcmd"
      sh -c "$dcmd" 2>&1 | tee -a "$OUT" | sed -n '1,60p'
      ;;
    *) say "================ $name: no shim (existing script, read: $cmd)";;
  esac
done
say "---- disk / links"
df -BG --output=avail "$D" | tail -1 | tee -a "$OUT"
ls -l /home/dan/clone-of-d/Strata-data/models/Q2_0/ 2>&1 | cut -c1-200 | tee -a "$OUT"
ls -l /home/dan/clone-of-d/Strata-data/models-new/ 2>&1 | cut -c1-200 | tee -a "$OUT"
say "GP_DRY_DONE (read $OUT)"
