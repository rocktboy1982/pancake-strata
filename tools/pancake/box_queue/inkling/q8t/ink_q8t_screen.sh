#!/bin/sh
# ink_q8t_screen.sh (stage inkq8screen) = THE ONE SCREEN of the Inkling Q8 trunk / Q8 unembedding lead (R4 of the best-bets plan): DECODE speed at 4K / 32K / 64K, arms stock, q8trunk, q8qkv, q8unembed, q8both, stocklate.
#   PHASE prof : (3 short runs, ~5 min) the engine's own per-section timing, STRATA_HIP_PROF=2 (decode graph off, hipEvents per section), arms stock / q8trunk / q8qkv, prompt 4096, gen 64:
#       ink_q8t_prof.py prints the median ms of qkvrg, wo_post, unemb ... and their share of the token = the cheap answer to "how much of a token are the dense GEMVs" (the kill rule of the lead: < 30 %)
#       and, for the q8 arms, what the Q8 kernels do to the qkvrg / wo_post sections.  Not a speed number (no graph).  Output $QRES/prof/prof-summary.txt.
#   PHASE plain: engine native bench, drafter OFF, one fresh process per (arm, prompt length, repetition), n = 3:
#       ink-q8.bin --bench --native <pack> --max-context 131072 --vram-experts-gb <fit> --draft off --prompt-len N --gen 256
#       (the way stage inkbase measured the stock baseline: 71.7 / 54.7 / 42.9 tok/s at 4096 / 32768 / 65536, MEASURED, spread <= 0.7%).
#   PHASE http : the DAILY STACK: Inkling through the HTTP server WITH the DFlash 2 drafter, fresh server per arm, bench_ink.py SSE timing (machinery of ink_cmb_http.sh), points 4096,32768,65536, 3 reps.
#       Arms of this phase = stock + the arms the plain phase calls GAIN + stocklate (a plain loss does not become a drafted gain: GQA lesson, plain +20..+51% became +4..+7% with the drafter); env INK_Q8T_HTTP_ARMS
#       ("a b" or "all") forces other arms; with no GAIN arm and no override the phase is skipped and says so.
# Arms (ink_q8t_arms.sh): q8trunk = STRATA_INK_Q8_TRUNK=1 (qkv+r+gate AND wo Q8), q8qkv = q8trunk with STRATA_INK_Q8_TRUNK_WO=0 (wo stays on the fused BF16 kernel: the Q8 wo costs two extra launches per visit),
#   q8unembed = STRATA_INK_Q8_UNEMBED=1, q8both.  EVERY q8 arm is LOSSY: a speed row is not a verdict, stage inkq8kl scores the quality.
# NOOP rule: if the engine says "unembedding left unchanged" the file already holds its unembedding at <= 8 bit (Q8_ROW would be larger): q8unembed is then identical to stock and q8both identical to q8trunk, the arm is
#   skipped after its first run and listed in NOOP_ARMS= of the report (this is what the byte arithmetic predicts for SQ-10; UNVERIFIED until the box says it).
# Per run the proof lines of the arm must ALL be in the engine log (else INERT: the arm is skipped).  Resumable (finished rows are not repeated; a finished HTTP arm has $QRES/http/<tag>.done).
# Output: $QRES/screen.csv, $QRES/screen-report.txt (median decode per arm and length, % vs the control mean, drift / noise marks, GAIN_ARMS= KL_ARMS= NOOP_ARMS= lines), logs in $QRES/screen/,
#   $QRES/http/ (per arm json/txt/server.log/engine.log), $QRES/inkq8http-summary.txt.  Last line INKQ8SCREEN_DONE rc=N; rc file $RES/inkq8screen.rc.
# ESTIMATE (not measured; inkbase averaged ~1.8 min per run over 4K..118K, the 118K run is not in this set): plain 6 arms x 3 lengths x 3 reps = 54 runs, about 1.3-1.7 h (fewer after a NOOP skip: 36 runs);
#   http about 8 min per arm x (2 + GAIN arms) = 24-40 min.  Env: INK_Q8T_PHASES ("plain http"), INK_Q8T_ARMS, INK_Q8T_LENS, INK_Q8T_REPS, INK_Q8T_GEN, INK_Q8T_POINTS, INK_Q8T_HTTP_ARMS.  Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/q8t/ink_q8t_common.sh
PHASES=${INK_Q8T_PHASES:-"prof plain http"}
ARMS=${INK_Q8T_ARMS:-"stock q8trunk q8qkv q8unembed q8both stock"}
LENS=${INK_Q8T_LENS:-"4096 32768 65536"}; REPS=${INK_Q8T_REPS:-3}; GEN=${INK_Q8T_GEN:-256}
POINTS=${INK_Q8T_POINTS:-"4096,32768,65536"}
CSV=$QRES/screen.csv; LOGD=$QRES/screen; REP=$QRES/screen-report.txt
finish() { echo "INKQ8SCREEN_DONE rc=$1"; echo "$1" > "$RES/inkq8screen.rc"; exit "$1"; }
q8_guard || finish 2
for _f in "$IKQ/ink_q8t_parse.py" "$IKQ/ink_q8t_report.py" "$IKQ/ink_q8t_prof.py" "$IKCMB/ink_cmb_summary.py"; do [ -e "$_f" ] || { say "ERROR: $_f missing"; finish 2; }; done
mkdir -p "$LOGD" "$QRES/http"
[ -s "$CSV" ] || echo "arm,len,rep,rc,prefill_ppts,prefill_s,decode_tps,decode_s,kv,raw" > "$CSV"
{ date; "$BIN" --version 2>&1 | head -1; sha256sum "$BIN" "$STOCK_BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; cat /sys/bus/pci/devices/*/current_link_speed 2>/dev/null | sort | uniq -c; echo "phases [$PHASES] arms [$ARMS] lens [$LENS] reps $REPS gen $GEN"; } > "$QRES/screen-env.txt" 2>&1
fails=0
NOOP_ARMS=""; UNEMB_NOOP=0
case " $PHASES " in *" prof "*)
  mkdir -p "$QRES/prof"; : > "$QRES/prof/prof-summary.txt"
  PARMS=${INK_Q8T_PROF_ARMS:-"stock q8trunk q8qkv"}
  for arm in $PARMS; do
    q8t_arm_def "$arm" || { say "unknown arm $arm"; continue; }
    log=$QRES/prof/$arm-4096.log
    say "PROF $arm (env [$AENV] STRATA_HIP_PROF=2)"
    env $AENV STRATA_HIP_PROF=2 timeout -k 60 1500 "$BIN" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len 4096 --gen 64 > "$log" 2>&1
    rc=$?
    miss=$(proofs_missing "$AGREPL" "$log")
    [ $rc -eq 0 ] && [ -z "$miss" ] || { fails=$((fails + 1)); say "PROF run $arm FAILED rc=$rc proofs-missing=[$miss]"; continue; }
    "$PYV" -I "$IKQ/ink_q8t_prof.py" "$log" | tee -a "$QRES/prof/prof-summary.txt"
    sleep 5
  done
;; esac
case " $PHASES " in *" plain "*)
  seen_stock=0
  for arm in $ARMS; do
    name=$arm
    if [ "$arm" = stock ]; then seen_stock=$((seen_stock + 1)); [ $seen_stock -ge 2 ] && name=stocklate; fi
    q8t_arm_def "$arm" || { say "unknown arm $arm"; continue; }
    if [ "$arm" = q8both ] && [ "$UNEMB_NOOP" = 1 ]; then say "arm q8both: the unembedding is unchanged (NOOP), the arm equals q8trunk: skipped"; NOOP_ARMS="$NOOP_ARMS q8both"; continue; fi
    EXE=$BIN; case $arm in stockbin|stockbinlate) EXE=$STOCK_BIN;; esac
    dead=0
    # a resumed screen: an unembed arm whose earlier log already says "left unchanged" is a NOOP, no new run
    case "$arm" in q8unembed|q8both)
      if cat "$LOGD/$name"-*.log 2>/dev/null | grep -a -q "unembedding left unchanged"; then
        UNEMB_NOOP=1; NOOP_ARMS="$NOOP_ARMS $arm"; say "arm $arm: an earlier log says the unembedding is unchanged (NOOP): no new run"; continue
      fi;;
    esac
    for n in $LENS; do
      [ $dead = 1 ] && break
      r=1
      while [ $r -le "$REPS" ]; do
        if grep -q "^$name,$n,$r,0," "$CSV"; then r=$((r + 1)); continue; fi
        say "RUN $name (env [$AENV]) len=$n rep=$r"
        log=$LOGD/$name-$n-$r.log
        env $AENV timeout -k 60 3000 "$EXE" --bench --native "$MODEL" --max-context 131072 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len "$n" --gen "$GEN" > "$log" 2>&1
        rc=$?
        set -- $("$PYV" -I "$IKQ/ink_q8t_parse.py" "$log")
        pp=${1:-}; ps=${2:-}; dt=${3:-}; ds=${4:-}; kvv=${5:-}
        miss=$(proofs_missing "$AGREPL" "$log")
        if [ $rc -ne 0 ] || [ -z "$dt" ] || [ -n "$miss" ]; then
          fails=$((fails + 1)); say "FAILED run rc=$rc proofs-missing=[$miss]: $(tail -3 "$log" | tr '\n' ' ' | cut -c1-300)"
          fr=$rc; [ "$fr" -eq 0 ] && fr=9
          echo "$name,$n,$r,$fr,,,,,,failed" >> "$CSV"
          if [ -n "$miss" ]; then dead=1; break; fi    # INERT: one failure per arm, the next arm
          r=$((r + 1)); continue
        fi
        echo "$name,$n,$r,0,$pp,$ps,$dt,$ds,$kvv,ok" >> "$CSV"
        say "  prefill=$pp ppts decode=$dt tps kv=$kvv"
        case "$arm" in q8unembed|q8both)
          if grep -a -q "unembedding left unchanged" "$log"; then
            UNEMB_NOOP=1; NOOP_ARMS="$NOOP_ARMS $arm"; dead=1
            say "arm $arm: $(grep -a -h 'unembedding left unchanged' "$log" | head -1 | cut -c1-240)"
            say "arm $arm is a NOOP (identical to its twin): the remaining runs are skipped"
            break
          fi;;
        esac
        r=$((r + 1))
        sleep 5
      done
    done
  done
  "$PYV" -I "$IKQ/ink_q8t_report.py" "$CSV" --noop "$NOOP_ARMS" | tee "$REP"
  say "report: $REP"
;; esac
case " $PHASES " in *" http "*)
  HARMS=${INK_Q8T_HTTP_ARMS:-}
  if [ "$HARMS" = all ]; then HARMS="q8trunk q8qkv q8unembed q8both"; for _a in $NOOP_ARMS; do HARMS=$(printf '%s\n' "$HARMS" | tr ' ' '\n' | grep -v -x "$_a" | tr '\n' ' '); done; fi
  if [ -z "$HARMS" ]; then HARMS=$(sed -n 's/^GAIN_ARMS=//p' "$REP" 2>/dev/null | tail -1); fi
  if [ -z "$(echo $HARMS)" ]; then
    say "PHASE http skipped: no arm gained plain decode in the report $REP and INK_Q8T_HTTP_ARMS is not set"
  else
    DRAFT=dflash2; HT=inkq8http; HD=$QRES/http
    HARMLIST="stock $HARMS stock"
    say "PHASE http arms: $HARMLIST (points $POINTS reps $REPS)"
    SRV=""
    stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
    trap 'stop_srv' EXIT INT TERM
    seen_stock=0; hnames=""
    for arm in $HARMLIST; do
      name=$arm
      if [ "$arm" = stock ]; then seen_stock=$((seen_stock + 1)); [ $seen_stock -ge 2 ] && name=stocklate; fi
      hnames="$hnames $name"
      q8t_arm_def "$arm" || { say "unknown arm $arm"; fails=$((fails + 1)); continue; }
      tag=$HT-$INK_MODEL-$DRAFT-$name
      [ -f "$HD/$tag.done" ] && { say "arm $name: already done ($tag.done): skipped"; continue; }
      CFG=$HD/$tag.config.json
      "$PYV" -I - "$CFG" "$BIN" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$DRAFT" "$HD/$tag.engine.log" "$INK_MODEL" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname = sys.argv[1:13]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision],
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
      say "== http arm $name ($DRAFT): env [$AENV]"
      cd "$WT" || finish 2
      env $AENV STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$HD/$tag.server.log" 2>&1 &
      SRV=$!
      t0=$(date +%s); ready=0
      while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
        grep -q "ready: http" "$HD/$tag.server.log" 2>/dev/null && { ready=1; break; }
        kill -0 "$SRV" 2>/dev/null || break
        sleep 3
      done
      if [ $ready -ne 1 ]; then say "FAIL arm $name: server not ready: $(tail -5 "$HD/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; fails=$((fails + 1)); continue; fi
      miss=$(proofs_missing "$AGREPL" "$HD/$tag.engine.log" "$HD/$tag.server.log")
      if [ -n "$miss" ]; then say "arm $name INERT: proof line(s) $miss not in the logs: not measured"; echo "INERT $miss" > "$HD/$tag.inert"; stop_srv; fails=$((fails + 1)); continue; fi
      grep -h -E "STRATA_INK_Q8|\[kv\]|drafting|DFlash" "$HD/$tag.engine.log" "$HD/$tag.server.log" 2>/dev/null | head -14 | cut -c1-260
      "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$INK_PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$DRAFT-$name" --out "$HD/$tag.json" 2>&1 | tee "$HD/$tag.txt"
      if [ -s "$HD/$tag.json" ] && ! grep -q '"error"' "$HD/$tag.json"; then touch "$HD/$tag.done"; else fails=$((fails + 1)); fi
      stop_srv
      sleep 15
    done
    "$PYV" -I "$IKCMB/ink_cmb_summary.py" --dir "$HD" --prefix "$HT-$INK_MODEL-$DRAFT-" --arms "$hnames" --out "$QRES/$HT-summary.txt" || fails=$((fails + 1))
    say "summary: $QRES/$HT-summary.txt"
  fi
;; esac
[ $fails -eq 0 ] && finish 0 || finish 1
