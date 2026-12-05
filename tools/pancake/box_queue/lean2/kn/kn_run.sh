#!/bin/sh
# kn_run.sh WHAT  (WHAT = screen | conf) - the work of the kernels stages knscreen / knconf.  PC 2026-12-04, NOT RUN, NOT queued.  Gate words live only in this file, never in a stage line.
#   screen  ONE screen, three parts in this order, each guarded: (A) the byte-parity tests on the card (hip_prefill_fused_iq with STRATA_PF_F16=2 STRATA_TEST_NH_PARITY=1; rdna_unr_parity; the old rdna_mmvq_parity as control),
#           (B) the dense-GEMV microbench (rdna_unr_parity --time: microseconds a launch per unroll count, no engine) whose verdict KEEP / KILL drops the unroll arms, (C) the abtest speed screen, spec 1700, arms
#           warmup, ref, t192, t256, rq, rq-unr8, rq-unr4, ref-late (cases short, edit, long64k).  A part-A failure drops the arms of that switch and says so; nothing is silently skipped.
#   conf    the ONE follow-up: the same spec, reps 2, arms KN_ARMS (default ref,t192,rq,rq-unr8,ref-late; 'ref' first; warmup is added), results knconf.*.  The coordinator names the arms that showed a direction in knscreen.
# EVERY arm runs ONE binary: $D/build-kn/strata (stage knmake).  Server and tools run from $D/knwt.  Exact switches only: a text difference between an arm and ref is a BUG, not noise (the harness flags it).
# LEAN (owner 2026-12-05, lean2): PREREAD=1 changes ONLY part (C): no warmup start and no ref-late arm (default ARMS = ref,t192,t256,rq,rq-unr8,rq-unr4), the pack read once, the abtest call built by pf_lean.py args and
#   checked with the harness parser, screen1 (1 start per arm; LEAN_BLOCK=4..6 = confirm tier, 2 starts per arm), the verdict by pf_verdict.py (pack kn-iq2xs; screen1 on this noisy stack reads NEEDS-BLOCK for any PROMOTE: stated in the summary).
#   Parts (A) parity on the card and (B) the microbench are UNCHANGED (they decide which arms exist).  Without PREREAD=1 this file behaves as before.
# Guards: results/knmake.rc must be 0, the exe, the tree, the pack, free disk >= 25 GiB (KN_FLOOR_GIB).  Results: $D/results/kn<what>.*, summaries kn<what>-summary.txt; engine logs results/kn-logs/.
# Overrides for stub dry runs: KN_D, KN_ENVFILE, KN_RESULTS, KN_TREE, KN_BUILD, KN_EXE, KN_DATA, KN_FLOOR_GIB, KN_ARMS, KN_CASES, KN_DRYONLY=1 (spec cut + copy only, no card, no engine).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${1:-}
case "$W" in screen|conf) ;; *) echo "usage: kn_run.sh screen|conf"; exit 2;; esac
ENVF=${KN_ENVFILE:-/home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh}
[ -f "$ENVF" ] || { echo "no env file $ENVF"; exit 2; }
set +u; . "$ENVF" || exit 1; set -u          # D, ABTEST_PYTHON, the ROCm environment (cd p24wt)
D=${KN_D:-${D:-/home/dan/clone-of-d/pancake-box/leads-test}}
R=${KN_RESULTS:-$D/results}
TREE=${KN_TREE:-$D/knwt}
B=${KN_BUILD:-$D/build-kn}
EXE=${KN_EXE:-$B/strata}
DATA=${KN_DATA:-/home/dan/clone-of-d/Strata-data}
FLOOR=${KN_FLOOR_GIB:-25}
NVME=${KN_NVME:-/home/dan/clone-of-d}
PY=${ABTEST_PYTHON:-python3}
SHARD=$DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf
PACKDIR=$DATA/packs/iq2_xs
case "$W" in
  screen) LABEL=knscreen; ARMS=${KN_ARMS:-warmup,ref,t192,t256,rq,rq-unr8,rq-unr4,ref-late}; REPS=1
          [ "${PREREAD:-0}" != 1 ] || ARMS=${KN_ARMS:-ref,t192,t256,rq,rq-unr8,rq-unr4};;
  conf)   LABEL=knconf;   ARMS=${KN_ARMS:-ref,t192,rq,rq-unr8,ref-late}; REPS=2;;
esac
mkdir -p "$R" "$R/kn-logs" 2>/dev/null
fail() { echo "REFUSED $LABEL: $2" > "$R/$LABEL.stdout"; echo "$1" > "$R/$LABEL.rc"; echo "KN_DONE $LABEL rc=$1"; cat "$R/$LABEL.stdout"; exit "$1"; }
free_gib() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc 0-9; }
drop_arms() { # drop_arms "a b c" : remove the named arms from ARMS
  for x in $1; do ARMS=$(echo ",$ARMS," | sed "s/,$x,/,/g; s/^,//; s/,\$//"); done
}
# ---- guards
{ [ -f "$R/knmake.rc" ] && grep -qx 0 "$R/knmake.rc"; } || fail 2 "results/knmake.rc is not 0 (stage knmake failed or did not run)"
[ -x "$EXE" ] || fail 2 "missing executable $EXE"
[ -d "$TREE/terminal/serve" ] && [ -f "$TREE/tools/pancake/abtest.py" ] || fail 2 "harness tools missing in $TREE"
for f in kn_spec.py kn_summary.py 1700-kn-screen.json; do [ -f "$HERE/$f" ] || fail 2 "missing $HERE/$f"; done
[ ! -L "$SHARD" ] && [ -f "$SHARD" ] || fail 2 "pack shard $SHARD missing or a symlink to the HDD"
[ -d "$PACKDIR" ] || fail 2 "pack dir $PACKDIR missing"
f=$(free_gib "$NVME"); [ "${f:-0}" -ge "$FLOOR" ] || fail 3 "free space ${f:-?} GiB on $NVME < $FLOOR GiB floor"
if [ "$W" = conf ]; then
  [ -f "$R/knscreen.rc" ] || fail 2 "results/knscreen.rc missing: the follow-up needs the screen first"
  case ",$ARMS," in ,ref,*) ;; *) fail 2 "KN_ARMS must start with ref (got $ARMS)";; esac
fi
unset STRATA_RAM_KEEP_GIB
sha1sum "$EXE" > "$R/$LABEL.exe.sha1" 2>&1
cd "$TREE" || fail 2 "cannot cd $TREE"
: > "$R/$LABEL.parts.txt"
note() { echo "$*" | tee -a "$R/$LABEL.parts.txt"; }
# ---- (A) parity on the card, (B) microbench: screen only, skipped under KN_DRYONLY
if [ "$W" = screen ] && [ "${KN_DRYONLY:-}" != 1 ]; then
  run_t() { # run_t NAME ENV... -- args : rc 0 pass, 77 skip, else fail; log results/knscreen-NAME.txt
    n=$1; shift; e=""; while [ "$1" != "--" ]; do e="$e $1"; shift; done; shift
    t=$(find "$B" -maxdepth 4 -name "$n" -type f -perm -u+x | head -1)
    [ -n "$t" ] || { note "PARITY $n: no binary under $B (knmake did not build it)"; return 9; }
    # shellcheck disable=SC2086
    env $e timeout -k 20 1500 "$t" "$@" > "$R/knscreen-$n.txt" 2>&1; r=$?
    note "PARITY $n rc=$r: $(tail -1 "$R/knscreen-$n.txt" | cut -c1-200)"; return $r
  }
  run_t hip_prefill_fused_iq STRATA_PF_F16=2 STRATA_TEST_NH_PARITY=1 -- --no-timing; rc_h=$?
  run_t rdna_unr_parity STRATA_RDNA_Q6K=1 -- ; rc_u=$?
  run_t rdna_mmvq_parity STRATA_RDNA_Q6K=1 -- ; rc_c=$?
  [ $rc_c -eq 0 ] || note "CONTROL rdna_mmvq_parity rc=$rc_c: the old RDNA GEMV bound check did not pass: read $R/knscreen-rdna_mmvq_parity.txt before trusting any rq arm"
  if [ $rc_h -ne 0 ]; then drop_arms "t192 t256"; note "DROPPED arms t192 t256: hip_prefill_fused_iq h11p parity rc=$rc_h (0 = byte-identical required; 77 = skipped = exactness not shown)"; fi
  if [ $rc_u -ne 0 ]; then drop_arms "rq-unr8 rq-unr4"; note "DROPPED arms rq-unr8 rq-unr4: rdna_unr_parity rc=$rc_u"; fi
  if [ $rc_u -eq 0 ]; then
    t=$(find "$B" -maxdepth 4 -name rdna_unr_parity -type f -perm -u+x | head -1)
    STRATA_RDNA_Q6K=1 timeout -k 20 1500 "$t" --time > "$R/knscreen-micro.txt" 2>&1; rc_m=$?
    $PY "$HERE/kn_summary.py" micro "$R/knscreen-micro.txt" "$R/knscreen-micro-summary.txt" > "$R/knscreen-micro.sumout" 2>&1; v=$?
    note "MICROBENCH rc=$rc_m: $(tail -1 "$R/knscreen-micro-summary.txt" 2>/dev/null | cut -c1-200)"
    if [ $v -eq 3 ]; then drop_arms "rq-unr8 rq-unr4"; note "DROPPED arms rq-unr8 rq-unr4: microbench verdict KILL (no unroll count 3% faster in the median row)"; fi
  fi
  case ",$ARMS," in *,ref,*) ;; *) fail 2 "ref is not left in ARMS=$ARMS";; esac
  case ",$ARMS," in *,rq-unr8,*|*,rq-unr4,*) ;; *) case ",$ARMS," in *,rq,*) drop_arms "rq"; note "DROPPED arm rq: the control of the unroll arms, none of them is left";; esac;; esac
  [ "$(echo "$ARMS" | tr ',' '\n' | grep -v -e '^warmup$' -e '^ref$' -e '^ref-late$' | wc -l)" -ge 1 ] || fail 6 "no candidate arm is left after the parity tests / microbench (see $R/$LABEL.parts.txt): the engine screen would measure nothing"
fi
# ---- (C) engine screen
CASES=${KN_CASES:-}
SPECN=1700-kn-screen
LEAN=0; PFH=${PF_HERE:-$D/pf}; LEANX=""
if [ "$W" = screen ] && [ "${PREREAD:-0}" = 1 ]; then
  LEAN=1; LEANX="--lean"
  [ -f "$PFH/pf_lean.py" ] && [ -f "$PFH/pf_preread.sh" ] && [ -f "$PFH/pf_verdict.py" ] && [ -f "$PFH/pf_harness_args.py" ] && [ -f "$PFH/screen_lean.sh" ] || fail 2 "PREREAD=1 but the pf tools / screen_lean.sh are missing in $PFH"
fi
$PY "$HERE/kn_spec.py" cut "$HERE/1700-kn-screen.json" "$R/$LABEL.spec.json" "$ARMS" "$EXE" "$REPS" "$CASES" $LEANX > "$R/$LABEL.spec.txt" 2>&1 || { cat "$R/$LABEL.spec.txt"; fail 2 "spec cut failed"; }
cp "$R/$LABEL.spec.json" "bench/specs/$SPECN.json" || fail 2 "cannot copy the spec into $TREE/bench/specs"
for a in $(echo "$ARMS" | tr ',' ' '); do : > "$R/kn-logs/1700-$a.log"; done      # the arms' logs are appended to by every start: begin empty
$PY tools/pancake/spec_lint.py --dir bench/specs --quiet > "$R/$LABEL.lint.txt" 2>&1 || true
[ "${KN_DRYONLY:-}" = 1 ] && { echo "KN_DRYONLY ok: $LABEL spec cut (arms $ARMS), no engine started"; exit 0; }
if [ $LEAN = 1 ]; then
  set +u; . "$PFH/screen_lean.sh"; SL_RESULTS=$R; export SL_RESULTS; screen_lean "$LABEL" "$SPECN" 1000 kn-iq2xs "${KN_SCREEN_TIMEOUT:-6000}"; rc=$?; set -u
else
timeout -k 100 "${KN_SCREEN_TIMEOUT:-6000}" $PY tools/pancake/abtest.py "bench/specs/$SPECN.json" --tier screen --regime-all --regime-prefill-min 1000 --regime-retries 2 --regime-pause 10 --out "$R/$LABEL.jsonl" > "$R/$LABEL.stdout" 2>&1
rc=$?
echo "SCREEN_DONE rc=$rc prefill-min=1000" >> "$R/$LABEL.stdout"
fi
echo $rc > "$R/$LABEL.rc"
sha1sum "$EXE" >> "$R/$LABEL.exe.sha1" 2>&1
$PY "$HERE/kn_summary.py" screen "$R" "$LABEL" "$ARMS" "$R/$LABEL.stdout" > "$R/$LABEL.sumout" 2>&1
[ $LEAN = 1 ] && [ -s "$R/$LABEL.pfverdict.txt" ] && { echo "---- LEAN VERDICT (pf_verdict.py, pack kn-iq2xs; screen1 on the noisy Flash-Next stack: PROMOTE / LOSS read NEEDS-BLOCK, BELOW-FLOOR is not a result) ----" >> "$R/$LABEL-summary.txt"; cat "$R/$LABEL.pfverdict.txt" >> "$R/$LABEL-summary.txt"; }
grep -q "PROOF PROBLEM" "$R/$LABEL-summary.txt" 2>/dev/null && PROOF=PROBLEM || PROOF=ok
echo "KN_DONE $LABEL rc=$rc proof=$PROOF arms=$ARMS$([ $LEAN = 1 ] && echo " lean=screen1")" >> "$R/$LABEL.stdout"
exit $rc
