# screen_lean.sh - SOURCE it (after the env file of the stage: cd tree, ABTEST_PYTHON, ROCm).  Defines  screen_lean NAME SPEC PMIN PACK [CAP_S]   PC-written 2026-12-05, NOT RUN on the box.
# The LEAN replacement of  screenp NAME SPEC PMIN  (mrgwt/.../screenp.sh, which stays untouched): same results names ($R/NAME.jsonl, $R/NAME.stdout, SCREEN_DONE line), but
#   - the spec in bench/specs/SPEC.json is turned into a lean copy bench/specs/SPEC-lean.json (pf_lean.py spec: no warmup arm, no late arm, drift_check False; LEAN_BLOCK=4..6 adds reps K);
#   - the abtest argument list is built by pf_lean.py args (screen1 = tier screen, 1 start per arm; LEAN_BLOCK=K = tier confirm --block K --outlier robust, 2 starts per arm A B B A) and checked with the
#     harness's own parser (pf_harness_args.py) BEFORE anything starts (refused: SCREEN_DONE rc=2, nothing started);
#   - the pack files are read once (pf_preread.sh) and ABTEST_PREREAD=1 is exported (the harness's own mincore-aware read before every start);
#   - after the run pf_verdict.py judges the jsonl against results/noise-floor.json (--needs-block-scope best --partial-floor) -> $R/NAME.pfverdict.txt, also appended to $R/NAME.stdout.
# Variables: D (set by the env file), SL_RESULTS (default $D/results), PF_HERE (default $D/pf), LEAN_BLOCK (0 / 4..6), LEAN_RETRIES (default 2), LEAN_PY (default python3: the helper tools are stdlib scripts).
# Returns the abtest rc (124 = the cap).  An existing non-empty $R/NAME.jsonl (a killed earlier run) is MOVED aside to NAME.jsonl.partial-HHMMSS (nothing is deleted), like nb_trio.sh does.  POSIX sh; the caller may run under `set -u` (everything here is defaulted).
screen_lean() {
  sl_n=${1:?name}; sl_sp=${2:?spec}; sl_pmin=${3:?pmin}; sl_pack=${4:?pack}; sl_cap=${5:-14400}
  sl_d=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
  sl_pfh=${PF_HERE:-$sl_d/pf}; sl_r=${SL_RESULTS:-$sl_d/results}; sl_hp=${LEAN_PY:-python3}; sl_run=${ABTEST_PYTHON:-python3}
  sl_blk=${LEAN_BLOCK:-0}; sl_barg=""; sl_mode=screen1
  if [ "$sl_blk" != 0 ]; then sl_barg="--block $sl_blk"; sl_mode=block; fi
  sl_lean=bench/specs/$sl_sp-lean.json
  mkdir -p "$sl_r" 2>/dev/null
  sl_refuse() { echo "REFUSED $sl_n: $1" > "$sl_r/$sl_n.stdout"; echo "SCREEN_DONE rc=2 prefill-min=$sl_pmin lean=$sl_mode refused" >> "$sl_r/$sl_n.stdout"; echo "$1"; return 2; }
  [ -f "$sl_pfh/pf_lean.py" ] && [ -f "$sl_pfh/pf_preread.sh" ] && [ -f "$sl_pfh/pf_verdict.py" ] && [ -f "$sl_pfh/pf_harness_args.py" ] || { sl_refuse "pf tools missing in $sl_pfh"; return 2; }
  [ -f "bench/specs/$sl_sp.json" ] || { sl_refuse "no bench/specs/$sl_sp.json in $(pwd)"; return 2; }
  if [ -s "$sl_r/$sl_n.jsonl" ]; then mv "$sl_r/$sl_n.jsonl" "$sl_r/$sl_n.jsonl.partial-$(date +%H%M%S)" || { sl_refuse "cannot move the old result file of $sl_n aside"; return 2; }; echo "NOTE moved an old $sl_n.jsonl aside (nothing deleted)"; fi
  "$sl_hp" "$sl_pfh/pf_lean.py" spec "bench/specs/$sl_sp.json" "$sl_lean" $sl_barg > "$sl_r/$sl_n.lean.txt" 2>&1 || { sl_refuse "lean spec failed: $(tail -1 "$sl_r/$sl_n.lean.txt")"; return 2; }
  SL_TAIL=$("$sl_hp" "$sl_pfh/pf_lean.py" args --pmin "$sl_pmin" $sl_barg --retries "${LEAN_RETRIES:-2}") || { sl_refuse "lean args failed"; return 2; }
  "$sl_hp" "$sl_pfh/pf_harness_args.py" --abtest "tools/pancake/abtest.py" -- "$sl_lean" $SL_TAIL --out "$sl_r/$sl_n.jsonl" > "$sl_r/$sl_n.args.txt" 2>&1 || { sl_refuse "the harness rejects the argument list: $SL_TAIL"; return 2; }
  # shellcheck disable=SC2046
  sh "$sl_pfh/pf_preread.sh" $("$sl_hp" "$sl_pfh/pf_lean.py" packs "$sl_lean") 2>&1 | tail -3
  ABTEST_PREREAD=1; export ABTEST_PREREAD
  # shellcheck disable=SC2086
  timeout -k 100 "$sl_cap" "$sl_run" tools/pancake/abtest.py "$sl_lean" $SL_TAIL --out "$sl_r/$sl_n.jsonl" > "$sl_r/$sl_n.stdout" 2>&1
  sl_rc=$?
  echo "SCREEN_DONE rc=$sl_rc prefill-min=$sl_pmin lean=$sl_mode" >> "$sl_r/$sl_n.stdout"
  "$sl_hp" -I "$sl_pfh/pf_verdict.py" "$sl_r/$sl_n.jsonl" --pack "$sl_pack" --file "$sl_r/noise-floor.json" --mode "$sl_mode" --needs-block-scope best --partial-floor --out "$sl_r/$sl_n.pfverdict.txt" >> "$sl_r/$sl_n.stdout" 2>&1
  return $sl_rc
}
