#!/bin/sh
# s1_ink.sh [--check]  (stage s1-ink) - R13: Inkling PREFILL CHUNK sweep + planner placement log read (AE1 / AE19).  PC-written 2026-12-04, NOT RUN, NOT queued.
# Needs the Inkling UNPARK WINDOW: stage s1-inkunpark before (a copy of the real inkklunpark line = ink_cmb_unpark.sh, which refuses while the Q2_0 shard is a real file) and s1-inkpark after
# (a copy of the real inkklpark line = dm_ikpark.sh).  Machinery: inkling/cmb/ink_cmb_common.sh (guards: binaries + sha256, pack verified and NOT a symlink to the HDD, disk floor 25 GiB) and the
# native bench of ink_chain_bench.sh (one fresh engine process per run: --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen 32).
# Binary: $D/bin/ink-all.bin (ONE binary for every arm; its sha256 is checked by cmb_guard_common).  The switch: STRATA_INK_MAX_PREFILL_CHUNK=N (N >= 64) sets guard_.max_prefill_chunk
# (ink_hip_backend.hip.cpp:923 on origin/ink-all; the engine prints '[ink-hip] dispatch guard: max_prefill_chunk N (cu_count C as HIP reports it)'; the comment there says a big discrete card lands in the
# <= 36 class = 2048).  Arms (RUN ORDER): default, c4096 (2x), c1024 (0.5x), plan806 (AE19: --vram-experts-gb 8.06 = the planner's figure for SQ-10 on 20 GiB, against the scripts' 9.81; ONE run at 32768),
# default-late (drift control).  Lengths INK_S1_LENS (default "32768 118000"), reps INK_S1_REPS (default 1: owner trim 2026-12-04, screen <= 30 min).  INK_S1_ARMS overrides the arm list.
# Proof per run: the dispatch-guard line must show the arm's chunk (c4096 -> 4096, c1024 -> 1024; default: recorded, not asserted).  A run whose line shows another number is INERT (the env was not honoured).
# AE19 check on EVERY log: the strings 'did not fit' and 'move to the' must be ABSENT (both strings exist in the binary: 2 and 1 occurrences, probed), the 'experts' placement lines are copied into the report.
# Exactness: chunking only; the ctx hash is NOT compared here (a prefill-only bench has no answer): a chunk win needs the Inkling parity / KL machinery (stage 2).  Kill: |delta| < 2% on both lengths.
# ESTIMATE (UNMEASURED; Inkling prefill 1884 tok/s at 4K falling to 1007 at 118K, T-2118; engine start about 1-2 min): default, c4096, c1024 at 2 reps x (32K about 0.5 min + 118K about 2 min + 2 starts) about 8-11 min each,
# plan806 about 2 min, default-late 1 rep of each length about 5 min: ESTIMATE after the trim to 1 rep: about 22-30 min (default, c4096, c1024 about 5-6 min each, plan806 2, default-late 5).  The kill criterion is the total: stop and trim INK_S1_REPS=1 if the first arm alone takes > 15 min.
# Results: $RES/s1ink/ (logs), $RES/s1ink.csv, $RES/s1ink-summary.txt, $RES/s1ink.rc.   Last line S1_DONE label=s1ink rc=N proof=ok|PROBLEM
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/cmb/ink_cmb_common.sh
LABEL=s1ink; MODE=${1:-}
ARMS=${INK_S1_ARMS:-"default c4096 c1024 plan806 default-late"}; LENS=${INK_S1_LENS:-"32768 118000"}; REPS=${INK_S1_REPS:-1}; GEN=${INK_S1_GEN:-32}
CSV=$RES/s1ink.csv; LOGD=$RES/s1ink; SUM=$RES/s1ink-summary.txt
finish() { echo "$1" > "$RES/s1ink.rc"; echo "S1_DONE label=$LABEL rc=$1 proof=${2:-n/a}"; exit "$1"; }
cmb_guard_common || finish 2
[ -f "$IKCMB/s1_inksum.py" ] || [ -f "${S1_W:-$D/s1}/s1_inksum.py" ] || { say "ERROR: s1_inksum.py missing"; finish 2; }
SUMPY=${S1_W:-$D/s1}/s1_inksum.py; [ -f "$SUMPY" ] || SUMPY=$IKCMB/s1_inksum.py
[ ! -s "$CSV" ] || { say "ERROR: $CSV already exists (never overwritten: move it away by hand)"; finish 2; }
arm_cfg() { # sets AENV AVX ALENS AWANT (the chunk the dispatch-guard line must show; empty = recorded only)
  AENV=""; AVX=$VRAM_EXPERTS_GIB; ALENS=$LENS; AWANT=""
  case "$1" in
    default|default-late) ;;
    c4096) AENV="STRATA_INK_MAX_PREFILL_CHUNK=4096"; AWANT=4096;;
    c1024) AENV="STRATA_INK_MAX_PREFILL_CHUNK=1024"; AWANT=1024;;
    plan806) AVX=8.06; ALENS=${LENS%% *};;
    *) return 1;;
  esac
}
if [ "$MODE" = "--check" ]; then
  for a in $ARMS; do arm_cfg "$a" || { echo "unknown arm $a"; exit 2; }; echo "arm $a: env [$AENV] vram-experts-gb $AVX lens [$ALENS] want-chunk [$AWANT]"; done
  echo "check ok: guards passed, binary $BIN"; exit 0
fi
mkdir -p "$LOGD"
echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,chunk_line,planner_bad,proof,raw" > "$CSV"
{ date; sha256sum "$BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; echo "arms [$ARMS] lens [$LENS] reps $REPS gen $GEN"; } > "$LOGD/header.txt" 2>&1
fails=0
for arm in $ARMS; do
  arm_cfg "$arm" || { say "unknown arm $arm"; fails=$((fails + 1)); continue; }
  reps=$REPS; case "$arm" in plan806|default-late) reps=1;; esac
  for n in $ALENS; do
    r=1
    while [ $r -le "$reps" ]; do
      log=$LOGD/$arm-$n-$r.log
      say "RUN $arm (env [$AENV] vram $AVX) len=$n rep=$r"
      env $AENV timeout -k 60 3000 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$AVX" --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
      rc=$?
      line=$(grep '^\[bench\]' "$log" | tail -1)
      pp=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\1/p'); ps=$(echo "$line" | sed -n 's/.*prefill=\([0-9.]*\) ppts (\([0-9.]*\)s).*/\2/p')
      dt=$(echo "$line" | sed -n 's/.*decode=\([0-9.]*\) tps agg (.*/\1/p')
      ch=$(sed -n 's/.*dispatch guard: max_prefill_chunk \([0-9]*\) .*/\1/p' "$log" | head -1)
      pbad=0; grep -q -F -e 'did not fit' -e 'move to the' "$log" && pbad=1
      proof=ok
      if [ -z "$ch" ]; then proof=NOCHUNKLINE; elif [ -n "$AWANT" ] && [ "$ch" != "$AWANT" ]; then proof=INERT; fi
      if [ $rc -ne 0 ] || [ -z "$pp" ]; then fails=$((fails + 1)); say "FAILED run rc=$rc: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"; echo "$arm,$n,$r,$([ $rc -eq 0 ] && echo 9 || echo $rc),,,,${ch:-},$pbad,failed,-" >> "$CSV"
      else echo "$arm,$n,$r,0,$pp,$ps,${dt:-},${ch:-},$pbad,$proof,ok" >> "$CSV"; fi
      say "  chunk=${ch:-none} planner_bad=$pbad proof=$proof $line"
      r=$((r + 1)); sleep 5
    done
  done
done
{ echo "== placement / chunk lines of the first log of each arm (AE1 / AE19 read)"; for arm in $ARMS; do f=$(ls "$LOGD/$arm"-*-1.log 2>/dev/null | head -1); [ -n "$f" ] && { echo "-- $arm: $f"; grep -E "dispatch guard|experts|vram|tier|did not fit|move to the" "$f" | head -12 | cut -c1-260; }; done; } > "$LOGD/placement-lines.txt" 2>&1
"$PYV" -I "$SUMPY" "$CSV" "$LOGD/placement-lines.txt" "$SUM" || fails=$((fails + 1))
PROOF=ok; grep -q "S1 PROOF PROBLEM" "$SUM" 2>/dev/null && PROOF=PROBLEM
[ $fails -eq 0 ] && finish 0 "$PROOF" || finish 1 "$PROOF"
