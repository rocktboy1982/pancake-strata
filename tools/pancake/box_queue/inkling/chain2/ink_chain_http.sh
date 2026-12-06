#!/bin/sh
# ink_cap_http.sh (stage inkcaphttp): the ink-cap arms over HTTP with real source-text prompts, the way ink_bench_http.sh measures the stock launch: per arm a FRESH server (the program `strata launch` starts,
# drafting DFlash 2 by default so the verify windows run, INK_DRAFT=off for the one-token decode arms), bench_ink.py against it (SSE timing + usage): TTFT, prefill tok/s, decode tok/s per point.
# The arm env is exported to the server and inherited by the engine; extra engine args of an arm (fp8: --kv fp8) go into the generated run config.  Arms: ink_cap_arms.sh.
# Real text matters for the verify arms (acceptance, window size, how correlated the expert routing of adjacent rows is): this stage is where the ECAP and the window-cost arms are judged for SPEED.
# Quality of the lossy arms (ecap*, int8*) is stage inkcapgate; read both before any conclusion.
# Env: INK_ARMS ("stock gqa kvcost gqakv ecap1 ecap2 ecap3 int8"), INK_DRAFT (dflash2|off), INK_POINTS ("short,edit,4096,32768,65536,118000"), INK_REPS (3), INK_GEN (256), INK_PORT (8099), INK_MODEL.
# Output: $RES/inkcaphttp-<model>-<draft>-<arm>.json / .txt / .server.log / .engine.log; marker .done per arm (delete it to repeat).  Last line: INKCAPHTTP_DONE rc=N.   Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
. $IKC/ink_chain_arms.sh
DRAFT=${INK_DRAFT:-dflash2}
ARMS=${INK_ARMS:-"stockbin stock gqa kvcost gqakv ecap2 int8 stocklate"}; POINTS=${INK_POINTS:-"edit,4096,32768,65536,118000"}; REPS=${INK_REPS:-2}; GEN=${INK_GEN:-256}
HT=${INK_TAG:-inkhttpall}
finish() { echo "INKHTTPALL_DONE tag=$HT rc=$1"; echo "$1" > "$RES/$HT.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -x "$STOCK_BIN" ] || { say "ERROR: $STOCK_BIN missing"; finish 2; }
grep -q -F "STRATA_INK_GQA_SHARED=1: global-visit attention" "$BIN" || { say "ERROR: the binary has no ink-cap switches (stage inkbuildall)"; finish 2; }
for f in "$MODEL" "$VISION" "$DF2" "$TOK/vocab.json" "$WT/terminal/serve/server.py" "$WT/bench/corpus/src"; do [ -e "$f" ] || { say "ERROR: $f missing"; finish 2; }; done
pack_where
[ "$HDDPACK" = 0 ] || [ "${INK_ALLOW_HDD:-0}" = 1 ] || { say "ERROR: the pack / vision / drafter is still on the HDD (stage inkunpark has not run or was refused): speed numbers would include HDD reads. INK_ALLOW_HDD=1 measures anyway."; finish 2; }
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap 'stop_srv' EXIT INT TERM
rc_all=0
for arm in $ARMS; do
  arm_def "$arm" || { say "unknown arm $arm"; continue; }
  tag=$HT-$INK_MODEL-$DRAFT-$arm
  EXE=$BIN; case $arm in stockbin|stockbinlate) EXE=$STOCK_BIN;; esac
  [ -f "$RES/$tag.done" ] && { say "arm $arm: already done ($tag.done): skipped"; continue; }
  CFG=$RES/$tag.config.json
  "$PYV" -I - "$CFG" "$EXE" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$DRAFT" "$RES/$tag.engine.log" "$INK_MODEL" "$AARGS" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname, extra = sys.argv[1:14]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision] + extra.split(),
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $arm ($DRAFT): env [$AENV] args [$AARGS]"
  cd "$WT" || finish 2
  env $AENV STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$RES/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$RES/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $arm: server not ready: $(tail -5 "$RES/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; rc_all=1; continue; fi
  if [ -n "$AGREP" ] && ! grep -q -F "$AGREP" "$RES/$tag.engine.log" "$RES/$tag.server.log" 2>/dev/null; then say "arm $arm INERT: proof line '$AGREP' not in the logs: not measured"; echo INERT > "$RES/$tag.inert"; stop_srv; rc_all=1; continue; fi
  grep -h -E "STRATA_INK_|\[kv\]|drafting|DFlash" "$RES/$tag.engine.log" "$RES/$tag.server.log" 2>/dev/null | head -12 | cut -c1-260
  "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$INK_PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$DRAFT-$arm" --out "$RES/$tag.json" 2>&1 | tee "$RES/$tag.txt"
  [ -s "$RES/$tag.json" ] && ! grep -q '"error"' "$RES/$tag.json" && touch "$RES/$tag.done" || rc_all=1
  stop_srv
  sleep 15
done
say "summary files: $RES/$HT-$INK_MODEL-*.txt"
finish $rc_all
