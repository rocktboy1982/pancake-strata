#!/bin/sh
# q3kcensus.sh (stage q3kcensus4 / any name): the share of the Q3_K GEMV in the DECODE window on the Q2_0 pack.  REWRITTEN on the PC 2026-12-04, NOT RUN, NOT QUEUED.
# WHY A REWRITE: attempts 1-3 (q3kcensus, q3kcensus2, q3kcensus3) died in seconds: tools/pancake/gpu_profile.py is stale (needs ROOT/.venv, imports q36_harness and strata_tokenizer from ROOT/tools/qwen35 and
#   ROOT/tools: neither path exists in the box worktrees).  This version profiles with the WORKING pattern of the stage gpuprof2 (mrgwt/bench/results/2026-12-02-arch/gpuprof2.v1.sh, done 2026-12-02):
#   rocprofv3 --kernel-trace --stats --output-format csv -d OUT -o prof -- python3 DRIVER --phases-out OUT/phases.json
#   where DRIVER = q3kcensus/q3k_profile_driver.py (a copy of profile_driver_stack.py: starts ONE engine in --serve mode, GEN/READY/T/DONE/QUIT protocol, QUIT so the engine exits by itself and rocprofv3
#   flushes its CSV) and the helpers come from the q20wt worktree (tools/pancake/box_chains/learn_profile_driver.py, profile_driver.py, terminal/tools/strata_tokenizer.py: all present there).
# Per arm: a NEW directory $B/out2/<arm>-short[.n] with prof_kernel_trace.csv, phases.json (+ .engine.log), driver.log, census.txt; q3k_phase_census.py cuts the trace at the driver's decode_short
#   window and prints q3k_census.py's table + the Q3K_CENSUS machine line.  The profiler slows decode ~1.6x: read shares, not speed.
# Arms (Q3C_ARMS, default for Q3C_BUILD=q3k): ref (STRATA_RDNA_Q3K unset = the generic Q3_K kernels), q3k1 (=1), exact (=exact), exact_rh (exact + REPACK=1 + HOIST=1), exact_rhf (+ FUSE=1).  Case short only
#   (Q3C_MID=32000 adds the 32K prefill + decode phases).  The preset is the q20-ref arm of spec 1303 (resolved by q20build/q20r2_trace_cfg.py; STRATA_DECODE_TIMING is dropped by the driver).
# Binary: Q3C_BUILD=q3k selects the tx-q3k build (alias; the path is built here, the stage line carries no gate word); else Q3C_EXE or $D/build-q20 (only ref and q3k1 exist there).
# ESTIMATE (not measured): per arm one engine start 6-10 min (33 GiB Q2_0 pack, as the q3kmake / q20 runs) + warm-up + 200-token prefill + 192 decode tokens under the profiler ~1 min + trace flush ~1 min
#   = 8-12 min; 5 arms = 40-60 min.  Quiet minutes for the stage line: 5.  Disk: traces ~80 MB per arm (gpuprof2 p1-stack: 83 MB for two decode phases) -> < 0.5 GiB; floor 25 GiB checked.
# Needs: results/q20r2make.rc = 0, the exe, the Q2_0 shard a REAL file + state-q20/ret.ok (a q3kret-style window around the stage), >= 25 GiB free, no foreign GPU job, rocprofv3 under $ROCM/bin.
# Output: $B/out2/<arm>-short/, $R/<STAGE>.txt (all census blocks + Q3K_CENSUS lines), $R/<STAGE>.rc.  STAGE name for the files = Q3C_STAGE (default q3kcensus4).  Last line: Q3KCENSUS_DONE rc=N.
# Stage line (no gate words):   q3kcensus4|5|Q3C_BUILD=q3k sh /home/dan/clone-of-d/pancake-box/leads-test/q3kcensus/q3kcensus.sh
# Stub overrides: Q3C_D Q3C_NVME Q3C_SHARD Q3C_EXE Q3C_CASES Q3C_ARMS Q3C_ROCM Q3C_PY Q3C_SKIP_BUSY=1 Q3C_SKIP_CFG=1 (use an existing $B/cfg.json) Q3C_TIMEOUT.
set -u
D=${Q3C_D:-/home/dan/clone-of-d/pancake-box/leads-test}
NVME=${Q3C_NVME:-/home/dan/clone-of-d}
SHARD=${Q3C_SHARD:-/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
EXE=${Q3C_EXE:-$D/build-q20/strata}
[ "${Q3C_BUILD:-}" = q3k ] && EXE=$D/build-q3k/strata
CASES=${Q3C_CASES:-short}
ARMS=${Q3C_ARMS:-ref q3k1}
[ "${Q3C_BUILD:-}" = q3k ] && [ -z "${Q3C_ARMS:-}" ] && ARMS="ref q3k1 exact exact_rh exact_rhf"
ROCM=${Q3C_ROCM:-/opt/rocm/core-10.0}
RP=$ROCM/bin/rocprofv3
PYB=${Q3C_PY:-python3}                    # the python gpuprof2 ran the driver with (rocprofv3 echoed 'python3 ...'); the driver only needs the stdlib + strata_tokenizer
STAGE=${Q3C_STAGE:-q3kcensus4}
WT=$D/q20wt
B=$D/q3kcensus
OUT=$B/out2
R=$D/results
fail() { echo "ERROR $STAGE: $2"; echo "$1" > "$R/$STAGE.rc"; echo "Q3KCENSUS_DONE rc=$1"; exit "$1"; }
mkdir -p "$R" "$OUT" 2>/dev/null
[ "$(cat "$R/q20r2make.rc" 2>/dev/null)" = 0 ] || fail 2 "results/q20r2make.rc is not 0"
[ -x "$EXE" ] || fail 2 "missing executable $EXE"
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] && [ -f "$D/state-q20/ret.ok" ] || fail 2 "Q2_0 shard is missing or parked (symlink) or state-q20/ret.ok is absent"
for f in tools/pancake/box_chains/learn_profile_driver.py tools/pancake/box_chains/profile_driver.py terminal/tools/strata_tokenizer.py; do
  [ -f "$WT/$f" ] || fail 2 "missing $WT/$f"
done
for f in q3k_profile_driver.py q3k_phase_census.py q3k_census.py probes/trace_common.py; do [ -f "$B/$f" ] || fail 2 "missing $B/$f"; done
[ -f "$D/q20build/q20r2_trace_cfg.py" ] && [ -f "$D/q20build/1303-q20r2-ecap.json" ] || fail 2 "missing q20build/q20r2_trace_cfg.py or the 1303 spec copy"
[ -x "$RP" ] || fail 2 "no rocprofv3 at $RP"
free_gb=$(df -BG --output=avail "$NVME" 2>/dev/null | tail -1 | tr -dc 0-9)
[ "${free_gb:-0}" -ge 25 ] || fail 3 "free disk ${free_gb:-?} GiB on $NVME is below the 25 GiB floor"
if [ "${Q3C_SKIP_BUSY:-0}" != 1 ] && pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then
  fail 3 "the box is busy: not starting"
fi
[ -f "$D/env-p24.sh" ] && { set +u; . "$D/env-p24.sh"; set -u; }   # ROCm 10.0 env (the q20r2make / q3kmake builds are pure 10.0 builds); it cds into p24wt: every path below is absolute
export PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$ROCM/lib:${LD_LIBRARY_PATH:-}"
if [ "${Q3C_SKIP_CFG:-0}" != 1 ]; then
  python3 "$D/q20build/q20r2_trace_cfg.py" "$WT" "$D/q20build/1303-q20r2-ecap.json" q20-ref "$B/cfg.json" || fail 4 "cannot resolve the q20-ref preset"
fi
[ -f "$B/cfg.json" ] || fail 4 "no $B/cfg.json"
: > "$R/$STAGE.txt"
nfail=0; nok=0
for cs in $CASES; do
  case "$cs" in short) MID=${Q3C_MID:-0};; *) fail 2 "unknown case $cs (only: short; Q3C_MID=32000 adds the 32K phases)";; esac
  for arm in $ARMS; do
    case "$arm" in
      ref)       E1=""; E2=""; E3=""; E4="";;
      q3k1)      E1="STRATA_RDNA_Q3K=1"; E2=""; E3=""; E4="";;
      exact)     E1="STRATA_RDNA_Q3K=exact"; E2=""; E3=""; E4="";;
      exact_rh)  E1="STRATA_RDNA_Q3K=exact"; E2="STRATA_RDNA_Q3K_REPACK=1"; E3="STRATA_RDNA_Q3K_HOIST=1"; E4="";;
      exact_rhf) E1="STRATA_RDNA_Q3K=exact"; E2="STRATA_RDNA_Q3K_REPACK=1"; E3="STRATA_RDNA_Q3K_HOIST=1"; E4="STRATA_RDNA_Q3K_FUSE=1";;
      *) fail 2 "unknown arm $arm";;
    esac
    O=$OUT/$arm-$cs
    if [ -e "$O" ]; then n=1; while [ -e "$O.$n" ]; do n=$((n + 1)); done; O=$O.$n; fi   # a new directory every time, nothing reused or deleted
    mkdir -p "$O" || fail 2 "mkdir $O"
    set --
    for e in "$E1" "$E2" "$E3" "$E4"; do [ -n "$e" ] && set -- "$@" --env "$e"; done
    MIDARG=""; [ "$MID" -gt 0 ] && MIDARG="--mid $MID"
    echo "$(date '+%F %T') profiling arm=$arm case=$cs -> $O"
    # shellcheck disable=SC2086
    timeout -k 60 "${Q3C_TIMEOUT:-2400}" "$RP" --kernel-trace --stats --output-format csv -d "$O" -o prof -- \
      "$PYB" "$B/q3k_profile_driver.py" --repo "$WT" --preset "$B/cfg.json" --exe "$EXE" --rocm "$ROCM" "$@" $MIDARG --phases-out "$O/phases.json" > "$O/driver.log" 2>&1
    rc=$?
    CSV=$(find "$O" -name '*kernel_trace.csv' | head -1)
    if [ -z "$CSV" ] || [ ! -s "$CSV" ] || [ ! -f "$O/phases.json" ]; then
      echo "arm=$arm case=$cs: no trace or no phases.json (rocprofv3 rc=$rc, see $O/driver.log and $O/phases.json.engine.log)" | tee -a "$R/$STAGE.txt"; nfail=$((nfail + 1)); continue
    fi
    : > "$O/census.txt"; crc=0
    for ph in decode_short $( [ "$MID" -gt 0 ] && echo decode32k ); do
      python3 -B -I "$B/q3k_phase_census.py" "$CSV" "$O/phases.json" --phase "$ph" --arm "$arm-$ph" >> "$O/census.txt" 2>&1 || crc=$?
    done
    # proof of the arm: (a) the env really reached the engine (driver.log ENV line + the engine's own STRATA_RDNA_Q3K line), (b) the intended kernel family ran
    pf=""
    case "$arm" in
      ref)       XL="";;
      q3k1)      XL="STRATA_RDNA_Q3K=1 repack=0 hoist=0 fuse=0";;
      exact)     XL="STRATA_RDNA_Q3K=exact repack=0 hoist=0 fuse=0";;
      exact_rh)  XL="STRATA_RDNA_Q3K=exact repack=1 hoist=1 fuse=0";;
      exact_rhf) XL="STRATA_RDNA_Q3K=exact repack=1 hoist=1 fuse=1";;
    esac
    if [ -n "$E1" ]; then
      grep -q "'${E1%%=*}': '${E1#*=}'" "$O/driver.log" || pf="env missing in driver.log"
      grep -q "$XL" "$O/phases.json.engine.log" 2>/dev/null || pf="$pf; engine log lacks the announce line '$XL'"
    else
      grep -q "'STRATA_RDNA_Q3K'" "$O/driver.log" && pf="ref arm carries STRATA_RDNA_Q3K"
      grep -q "STRATA_RDNA_Q3K=" "$O/phases.json.engine.log" 2>/dev/null && pf="$pf; ref engine log has an announce line"
    fi
    case "$arm" in
      q3k1) grep -q 'q3k_wave_fast ' "$O/census.txt" || pf="$pf; INERT: no q3k_wave_fast kernel calls";;
      exact*) grep -q 'q3k_wave_variant ' "$O/census.txt" || pf="$pf; INERT: no q3k_wave_variant kernel calls";;
    esac
    [ -z "$pf" ] && pf=ok
    { echo "== arm=$arm case=$cs (rocprofv3 rc=$rc, census rc=$crc, proof: $pf)"; cat "$O/census.txt"; } >> "$R/$STAGE.txt"
    if [ $crc -eq 0 ] && [ "$pf" = ok ] && grep -q '^Q3K_CENSUS ' "$O/census.txt"; then nok=$((nok + 1)); else nfail=$((nfail + 1)); fi
  done
done
echo "$STAGE: $nok census blocks ok, $nfail failed" | tee -a "$R/$STAGE.txt"
if [ "$nok" -ge 1 ] && [ "$nfail" -eq 0 ]; then echo 0 > "$R/$STAGE.rc"; echo "Q3KCENSUS_DONE rc=0"; exit 0; fi
fail 5 "$nok ok, $nfail failed (see $R/$STAGE.txt)"
