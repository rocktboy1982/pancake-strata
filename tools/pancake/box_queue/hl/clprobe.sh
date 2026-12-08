#!/bin/sh
# clprobe.sh - read-only probe of the CHEAP-LEADS package on the REAL box files (no engine started): the guards, the spec cuts, the exe check and the command line of every mode,
# the pass-probe dry run through the real harness (presets, set builder), and the selftest of the probe maths.  Writes only: bench/specs/15xx copies in dmwt and temp files in $TMPDIR.
# Run:  sh $D/hl/clprobe.sh      (the cl-* stage lines carry no gate words, nor does this command line)
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$D/cheapleads
. $D/env-p24.sh || exit 1
PY=${ABTEST_PYTHON:-python3}
for m in adapt-scr hsa-scr health-scr pass-scr adapt-cnf hsa-cnf health-cnf pass-cnf; do
  echo "== $m"
  sh $W/cl_run.sh $m --check 2>&1 | tail -4 | cut -c1-300
done
echo "== probe maths selftest"
$PY $W/cl_pass.py selftest 2>&1 | tail -1
echo "== binary check (the switch string and the log line are in the exe the stages use)"
for f in $D/build-dm/st[r]ata; do [ -x "$f" ] && { printf '%s ADAPT_MID strings: ' "$f"; grep -a -c 'STRATA_ADAPT_MID' "$f"; printf 'mid-coverage log strings: '; grep -a -c 'mid-coverage expert cache' "$f"; }; done
echo "== existing real logs: count of the #4870 mid-coverage line (0 = the HIP default is off here)"
for f in $D/results/dm-logs/*.log $D/results/dmscreen/*.engine.log; do [ -f "$f" ] && printf '%s ' "$(grep -a -c 'mid-coverage' "$f")"; done; echo
echo "CLPROBE DONE"
