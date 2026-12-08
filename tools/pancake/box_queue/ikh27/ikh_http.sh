#!/bin/sh
# ikh_http.sh MODE [--check]   MODE = lookup | pwr | conc | trace      (stages ikhlookup ikhpwr ikhconc ikhtrace)   PC-written 2026-12-06, NOT RUN, NOT QUEUED.
# One runner for the four box programs of branch port/v0227-inkling; every arm = one fresh HTTP server (the DAILY STACK: DFlash 2 drafter unless the arm says off) + bench_ink.py, the machinery of
# ink_cmb_http.sh (config json, 'ready: http', proof lines or INERT, one summary).  Needs the Inkling UNPARK WINDOW (guards refuse while the pack is a symlink to the HDD) and, for lookup, stage ikhmake.
#   lookup  spec 1940  arms stock lookup4 lookup3 lookup4-max3 lookup4-nodraft nodraft stocklate     points edit,4096,32768   reps 3   (binary bin/ink-ikh.bin)
#   pwr     spec 1941  arms A1 B1 B2 A2 (A = as found, B = level manual + profile COMPUTE through the root helper s1-pwr-root; refuses rc 6 BEFORE touching the GPU when the helper is absent; a trap
#                      restores; the state found must equal the state at the end, else rc 7)  points edit,4096,32768  reps 2   (binary bin/ink-dev27.bin)
#   conc    spec 1942  arms single conc2 single-late: conc2 = engine --parallel 2 and TWO bench_ink.py clients started together (the second one on a corpus copy with a different first file, so the two prompts
#                      differ from the first token and no prefix is shared); points edit,4096  reps 3   (binary bin/ink-dev27.bin)
#   trace   spec 1943  arms dev trace (STRATA_INK_ROUTE_TRACE=$RES/ikh/route-trace.txt), points edit,4096,32768, gen 512, reps 1; afterwards the CPU analyser tools/pancake/ink_route_trace.py reads the file
# Overrides: INK_IKH_ARMS INK_POINTS INK_REPS INK_GEN INK_PORT.  Results: $RES/ikh/<mode>/  (json, txt, server.log, engine.log, <tag>.done / .inert), $RES/ikh/ikh<mode>-summary.txt, rc $RES/ikh/ikh<mode>.rc.  Last line IKH_DONE mode=M rc=N
# Judge: decode tok/s against the MEAN of the stock and the late control; fast-regime rows only; >5% control drift = ORDER EFFECT.  Lookup arms: the engine prints its '[ink-lookup] steps ...' counter line when it
# exits (the server's TERM closes the engine's input); the line is copied into the summary (hits, accepted share).  ESTIMATES (UNMEASURED): lookup about 70 min, pwr about 35 min, conc about 30 min, trace about 15 min.
set -u
MODE=${1:-}; CHK=${2:-}
case "$MODE" in lookup) INK_BIN=/home/dan/clone-of-d/pancake-box/leads-test/bin/ink-ikh.bin;; pwr|conc|trace) INK_BIN=/home/dan/clone-of-d/pancake-box/leads-test/bin/ink-dev27.bin;; *) echo "usage: ikh_http.sh lookup|pwr|conc|trace [--check]"; exit 2;; esac
export INK_BIN
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/cmb/ink_cmb_common.sh
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/ikh_arms.sh"
IKR=$RES/ikh; HD=$IKR/$MODE; mkdir -p "$HD"
case "$MODE" in
  lookup) ARMS=${INK_IKH_ARMS:-"stock lookup4 lookup3 lookup4-max3 lookup4-nodraft nodraft stocklate"}; POINTS=${INK_POINTS:-"edit,4096,32768"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256};;
  pwr)    ARMS=${INK_IKH_ARMS:-"A1 B1 B2 A2"}; POINTS=${INK_POINTS:-"edit,4096,32768"}; REPS=${INK_REPS:-2}; GEN=${INK_GEN:-256};;
  conc)   ARMS=${INK_IKH_ARMS:-"single conc2 single-late"}; POINTS=${INK_POINTS:-"edit,4096"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256};;
  trace)  ARMS=${INK_IKH_ARMS:-"dev trace"}; POINTS=${INK_POINTS:-"edit,4096,32768"}; REPS=${INK_REPS:-1}; GEN=${INK_GEN:-512};;
esac
PORT=${INK_PORT:-8099}
finish() { echo "IKH_DONE mode=$MODE rc=$1"; echo "$1" > "$IKR/ikh$MODE.rc"; exit "$1"; }
cmb_guard_common || finish 2
[ -x "$IKH_BIN" ] || [ "$MODE" != lookup ] || { say "ERROR $IKH_BIN missing (stage ikhmake)"; finish 2; }
[ -x "$DEV_BIN" ] || [ "$MODE" = lookup ] || { say "ERROR $DEV_BIN missing (stage nbink-dev27)"; finish 2; }
for f in "$WT/terminal/serve/server.py" "$WT/bench/corpus/src" "$IK/bench_ink.py"; do [ -e "$f" ] || { say "ERROR $f missing"; finish 2; }; done
H=/usr/local/sbin/s1-pwr-root; PDEV=${S1_PWR_DEV:-/sys/class/drm/card1/device}
pidx() { sed -n 's/^ *\([0-9][0-9]*\) *[A-Z0-9_]*\*:.*/\1/p' "$PDEV/pp_power_profile_mode" | head -1; }
if [ "$MODE" = pwr ]; then
  [ -f "$PDEV/pp_power_profile_mode" ] || { say "ERROR no $PDEV/pp_power_profile_mode"; finish 2; }
  LV0=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null); AI0=$(pidx)
  [ -x "$H" ] && [ "$(stat -c %U "$H" 2>/dev/null)" = root ] && sudo -n "$H" status >/dev/null 2>&1 || { say "REFUSED (GPU untouched): the root helper $H is not installed root-owned or sudo -n is not allowed for it (owner action, as for stage s1-pwr)"; finish 6; }
  say "state found: level=$LV0 active_profile_index=$AI0"
  restore() { sudo -n "$H" restore; }
  trap 'restore >/dev/null 2>&1' EXIT INT TERM
fi
if [ "$CHK" = "--check" ]; then
  for a in $ARMS; do ikh_arm_def "$a" || { echo "unknown arm $a"; exit 2; }; echo "arm $a: exe $EXE draft $DRAFT parallel $PAR env [$AENV] proofs [$AGREPL]"; done
  echo "check ok: guards passed, mode $MODE, points $POINTS reps $REPS gen $GEN"; exit 0
fi
{ date; sha256sum "$INK_BIN" "$STOCK_BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; echo "mode $MODE arms [$ARMS] points [$POINTS] reps $REPS gen $GEN"; } > "$HD/header.txt" 2>&1
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap_all() { stop_srv; [ "$MODE" = pwr ] && sudo -n "$H" restore >/dev/null 2>&1; }
trap 'trap_all' EXIT INT TERM
rc_all=0; seen_stock=0; names=""
for arm in $ARMS; do
  name=$arm
  if [ "$arm" = stock ] || [ "$arm" = single ] || [ "$arm" = dev ]; then seen_stock=$((seen_stock + 1)); fi
  ikh_arm_def "$arm" || { say "unknown arm $arm"; rc_all=1; continue; }
  names="$names $name"
  tag=ikh$MODE-$name
  [ -f "$HD/$tag.done" ] && { say "arm $name: already done: skipped"; continue; }
  if [ "$MODE" = pwr ]; then
    case "$arm" in A*) restore || { say "restore failed before $arm"; rc_all=7; break; };; B*) sudo -n "$H" set COMPUTE || { say "set COMPUTE failed before $arm"; rc_all=7; break; };; esac
    say "run $arm: level=$(cat "$PDEV/power_dpm_force_performance_level") profile=$(pidx)"
  fi
  CFG=$HD/$tag.config.json
  "$PYV" -I - "$CFG" "$EXE" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$PORT" "$DRAFT" "$HD/$tag.engine.log" "$PAR" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, par = sys.argv[1:13]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision],
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-sq-10", "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": int(par), "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $name (mode $MODE): exe $(basename "$EXE") draft $DRAFT parallel $PAR env [$AENV]"
  cd "$WT" || finish 2
  [ "$MODE" = trace ] && [ "$arm" = trace ] && : > "$RES/ikh/route-trace.txt"
  env $AENV STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$PORT" > "$HD/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$HD/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $name: server not ready: $(tail -5 "$HD/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; rc_all=1; continue; fi
  miss=$(ikh_proofs_missing "$AGREPL" "$HD/$tag.engine.log" "$HD/$tag.server.log")
  if [ -n "$miss" ]; then say "arm $name INERT: proof line(s) $miss not in the logs: not measured"; echo "INERT $miss" > "$HD/$tag.inert"; stop_srv; rc_all=1; continue; fi
  grep -h -E "STRATA_INK_|\[ink-lookup\]|drafting|DFlash" "$HD/$tag.engine.log" "$HD/$tag.server.log" 2>/dev/null | head -14 | cut -c1-260
  if [ "$arm" = conc2 ]; then
    C2=$HD/corpus2; rm -rf "$C2"; mkdir -p "$C2"; cp -r "$WT/bench/corpus/src/." "$C2/"
    printf '// ikh conc2 second client: a different first file so the two prompts differ from the first token\nint ikh_conc2_marker(int x) { return x * 3 + 1; }\n' > "$C2/000_ikh_conc2.cpp"
    s1=$(date +%s)
    "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "conc2-c1" --out "$HD/$tag-c1.json" > "$HD/$tag-c1.txt" 2>&1 &
    P1=$!
    "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$PORT" --corpus "$C2" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "conc2-c2" --out "$HD/$tag-c2.json" > "$HD/$tag-c2.txt" 2>&1 &
    P2=$!
    wait $P1; e1=$(date +%s); wait $P2; e2=$(date +%s)
    echo "client1 wall $((e1 - s1)) s, client2 wall $((e2 - s1)) s (both started together); read each client's decode tok/s in the two .txt files and ADD them for the aggregate" | tee "$HD/$tag.overlap.txt"
    cat "$HD/$tag-c1.txt" "$HD/$tag-c2.txt"
    [ -s "$HD/$tag-c1.json" ] && [ -s "$HD/$tag-c2.json" ] && touch "$HD/$tag.done" || rc_all=1
  else
    "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$MODE-$name" --out "$HD/$tag.json" 2>&1 | tee "$HD/$tag.txt"
    [ -s "$HD/$tag.json" ] && ! grep -q '"error"' "$HD/$tag.json" && touch "$HD/$tag.done" || rc_all=1
  fi
  stop_srv
  case "$AENV" in *STRATA_INK_LOOKUP*) grep -h "\[ink-lookup\] steps" "$HD/$tag.engine.log" "$HD/$tag.server.log" 2>/dev/null | tail -1 | tee "$HD/$tag.lookup-stats.txt"; [ -s "$HD/$tag.lookup-stats.txt" ] || say "WARN no [ink-lookup] counter line at exit for arm $name (engine killed before it printed?)";; esac
  sleep 15
done
if [ "$MODE" = pwr ]; then
  restore || rc_all=7
  LV1=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null); AI1=$(pidx)
  if [ "$LV1" != "$LV0" ] || [ "$AI1" != "$AI0" ]; then say "STATE NOT RESTORED: found level=$LV0 profile=$AI0, now level=$LV1 profile=$AI1. By hand: echo $AI0 | sudo tee $PDEV/pp_power_profile_mode; echo $LV0 | sudo tee $PDEV/power_dpm_force_performance_level"; rc_all=7
  else say "state restored: level=$LV1 profile=$AI1 (as found)"; fi
fi
SUM=$IKR/ikh$MODE-summary.txt
if [ "$MODE" != conc ] && [ -f "$IKCMB/ink_cmb_summary.py" ]; then "$PYV" -I "$IKCMB/ink_cmb_summary.py" --dir "$HD" --prefix "ikh$MODE-" --arms "$(echo $names | tr -s ' ')" --out "$SUM" || rc_all=1; fi
if [ "$MODE" = trace ] && [ -s "$RES/ikh/route-trace.txt" ]; then
  A=$WT/tools/pancake/ink_route_trace.py; [ -f "$A" ] || A=$IK/ink_route_trace.py
  [ -f "$A" ] && "$PYV" -I "$A" "$RES/ikh/route-trace.txt" > "$IKR/ikhtrace-analysis.txt" 2>&1 && say "analysis: $IKR/ikhtrace-analysis.txt" || say "WARN analyser not run (file or arguments: read the script's --help on the box)"
fi
say "summary: $SUM"
finish $rc_all
