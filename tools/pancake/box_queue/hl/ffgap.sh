#!/bin/sh
# wait for a GAP between stages (last run.log event END/FAIL, no rd_run process), then install the fail-fast package; then give the next Q2_0 gate (qg3) the generic-shim route + RD_WATCH_DRY=1. Idempotent, logs to stdout (hl/ffgap.log). Gives up after 4 h.
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
end=$(( $(date +%s) + 14400 ))
echo "ffgap start $(date +%T)"
while [ $(date +%s) -lt $end ]; do
  last=$(grep -E ' (START|END|FAIL) ' run.log | tail -n 1)
  case "$last" in
    *" END "*|*" FAIL "*)
      if [ "$(ps -eo args | grep -c '[r]d_run.sh')" = 0 ] && [ ! -e LEADS_PAUSE ]; then
        L=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1)
        if python3 ff/install_failfast.py --expect-last "$L" > hl/ffinst.out 2>&1; then
          echo "INSTALLED $(date +%T)"; tail -n 6 hl/ffinst.out | cut -c1-200
          python3 - <<'PY'
import os, shutil
D = "/home/dan/clone-of-d/pancake-box/leads-test"; ST = D + "/stages.txt"; BK = ST + ".bak-ffqg3"
if not os.path.exists(BK):
    shutil.copyfile(ST, BK)
    out = []; n = 0
    for l in open(ST, encoding="utf-8").read().split("\n")[:-1]:
        if l.split("|")[0] == "gp-q20-qg3" and "RD_WATCH_DRY=" not in l:
            a, q, c = l.split("|", 2)
            c = c.replace(D + "/env-pos27-102q.sh", D + "/env-pos27-102.sh")
            l = "%s|%s|RD_WATCH_DRY=1 %s" % (a, q, c); n += 1
        out.append(l)
    open(ST + ".tmp", "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n"); os.replace(ST + ".tmp", ST)
    print("qg3 line edited:", n)
PY
          grep -E '^gp-q20-qg3' stages.txt | cut -c1-200
          exit 0
        fi
        echo "install refused/failed at $(date +%T): $(tail -n 2 hl/ffinst.out | tr '\n' ' ' | cut -c1-200)"
      fi;;
  esac
  sleep 1
done
echo "ffgap gave up $(date +%T)"
