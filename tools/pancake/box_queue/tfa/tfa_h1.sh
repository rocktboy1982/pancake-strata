#!/bin/sh
# tfa_h1.sh (stage tfa-h1): T-H on IQ3_S arena: routing + router-weight trace for the offline simulators, same machinery as q20r2trace (only run after it succeeded). NOT RUN.
# Preset = arm 'ref' of spec 1452 (build-q20 binary, arena recipe); conv_trace runs from the q20-r2 worktree $D/q20wt through the audited wrapper; the engine runs inside a 58G memory scope (the IQ3_S arena is 46.9 GiB; the same cap as iq3a24*).
# Output $D/tfa/trace-iq3/iq3.stwt (+ iq3.trace, iq3.requests.json, iq3.engine.log, cfg.json). Estimate ~12 min (label ESTIMATE: q20r2trace est ~10 min, never run). Last line: tfa-h1 DONE rc=N
. "${TFA_COMMON:-$(dirname "$0")/tfa_common.sh}"
ST=tfa-h1
OUT=$T/trace-iq3; WT=$D/q20wt; Q=$D/q20build
sh "$T/tfa_pre.sh" $ST nvme25 rc0:q20r2make.rc rc0:q20r2trace.rc "bin:$D/build-q20/strata" "file:$T/specs/1452-tfa-b2-iq3s-arena-ecap-vs-wbudget.json" "file:$Q/q20r2_trace_cfg.py" "file:$Q/q20r2_conv_trace.py" "file:$WT/tools/pancake/conv_trace.py" "file:$DATA/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" || exit $?
busy_now && fail $ST 3 "the box is busy: not starting"
mkdir -p "$OUT"
. "$D/env-p24.sh" || fail $ST 2 "env-p24.sh"      # ROCm 10.0 env, ABTEST_PYTHON; the cd is changed below
PYBIN=${ABTEST_PYTHON:-python3}
python3 "$Q/q20r2_trace_cfg.py" "$WT" "$T/specs/1452-tfa-b2-iq3s-arena-ecap-vs-wbudget.json" ref "$OUT/cfg.json" || fail $ST 4 "cannot resolve the ref preset"
cd "$WT" || fail $ST 2 "cd $WT"
STRATA_WINDOW_TRACE_WEIGHTS=1 STRATA_WINDOW_TRACE_MAX_MB=${TRACE_MAX_MB:-2048} \
  systemd-run --user --scope -q -p MemoryMax=58G -p MemorySwapMax=0 -- \
  env STRATA_WINDOW_TRACE_WEIGHTS=1 STRATA_WINDOW_TRACE_MAX_MB=${TRACE_MAX_MB:-2048} \
  "$PYBIN" "$Q/q20r2_conv_trace.py" "$WT" "$OUT/cfg.json" "$OUT" --max-new 384 --tag iq3 --window-trace "$OUT/iq3.stwt"
rc=$?
ls -l "$OUT" 2>/dev/null
[ $rc -eq 0 ] && [ -s "$OUT/iq3.stwt" ] || fail $ST 5 "conv_trace rc=$rc or no iq3.stwt (see $OUT/iq3.engine.log)"
echo 0 > "$R/$ST.rc"; echo "$ST DONE rc=0"; exit 0
