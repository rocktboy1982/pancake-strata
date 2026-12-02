#!/bin/sh
# iostat_during.sh OUTFILE [INTERVAL_S] - run `iostat -x INTERVAL` into OUTFILE until stopped.  Pid in OUTFILE.pid; stop with:  kill $(cat OUTFILE.pid)
# Usage (stage pleio):  sh iostat_during.sh results/pleio-iostat.txt 2 &   ...replay...   kill $(cat results/pleio-iostat.txt.pid)
# Safe: no pkill, only its own pid file; exits by itself after 6 hours; a missing iostat (sysstat) is reported in OUTFILE, never an error for the stage.
OUT=${1:?usage: iostat_during.sh OUTFILE [INTERVAL_S]}
IV=${2:-2}
mkdir -p "$(dirname "$OUT")"
if ! command -v iostat >/dev/null 2>&1; then echo "iostat not installed (sysstat): no disk trace" > "$OUT"; exit 0; fi
echo "# started $(date -Is) interval ${IV}s (read aqu-sz / r/s / rkB/s / %util of the PLE disk per interval; correlate with the replay timestamps)" > "$OUT"
iostat -x -t -d "$IV" 10800 >> "$OUT" 2>&1 &
echo $! > "$OUT.pid"
wait
