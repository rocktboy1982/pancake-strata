#!/bin/sh
# ink_cmb_http.sh (stage inkcmbhttp): the DAILY STACK bench of the combination arms: Inkling through the HTTP server WITH the DFlash 2 drafter (what inkhttpall2 measured), fresh server per arm,
# bench_ink.py against it (SSE timing + usage): TTFT, prefill tok/s, decode tok/s per point.  Machinery copied from chain2/ink_chain_http.sh (config json, server start, 'ready: http', INERT check, summary);
# changes: (1) arms from ink_cmb_arms.sh with a MULTI-proof list (every proof string must be in the engine/server log, else the arm is INERT and not measured), (2) every result under
# $CRES/http/ with the tag prefix inkcmbhttp (nothing of inkhttpall2 is reused), (3) 3 reps (inkhttpall2 had 2 and a 49-58 tok/s range at 64K), (4) one summary table (ink_cmb_summary.py) judged against the
# MEAN of stock and stocklate with the order-effect rule (drift > 5% = ORDER EFFECT).
# Arms INK_CMB_HTTP_ARMS (default "stock gqa gqa-dec16 gqa-dec16-f31 all4 stocklate"; stocklate = the stock arm again at the end = drift control), points INK_POINTS (default "edit,4096,32768,65536,118000"),
# INK_REPS (3), INK_GEN (256), INK_MODEL (SQ-10), INK_PORT (8099).  A finished arm has $CRES/http/<tag>.done (delete it to repeat).
# PREDICTION (DERIVED from ink_hip_combo.h rules + inkhttpall2, not measured): gqa-dec16 == gqa within noise (GQA wins over DEC_SPLITS on one-token steps AND verify windows use GQA for 2..16 rows: DEC_SPLITS
# only stays for 2..4-row non-verify batches); gqa-dec16-f31 == gqa within noise or +1-2% at 4K (fuse bits 1,2,8,16 on the other visits); all4 = gqa-dec16-f31 decode, prefill +60..+90% (GFX11_FAST).
# FALSIFIED by: gqa-dec16 differing from gqa by more than the stock-vs-stocklate spread.
# ESTIMATE (not measured; inkhttpall2: 8 arms x 2 reps = 64 min, ~8 min per arm): 6 arms x 3 reps ~ 12 min per arm => about 70 min (all4 prefill is shorter).  Box job, NOT RUN.
# Output: $CRES/http/inkcmbhttp-<model>-dflash2-<arm>.json/.txt/.server.log/.engine.log, $CRES/inkcmbhttp-summary.txt.  Last line INKCMBHTTP_DONE rc=N (rc file $CRES/inkcmbhttp.rc).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/cmb/ink_cmb_common.sh
DRAFT=dflash2
ARMS=${INK_CMB_HTTP_ARMS:-"stock gqa gqa-dec16 gqa-dec16-f31 all4 stocklate"}; POINTS=${INK_POINTS:-"edit,4096,32768,65536,118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
HT=${INK_CMB_HTTP_TAG:-inkcmbhttp}
HD=$CRES/http
finish() { echo "INKCMBHTTP_DONE tag=$HT rc=$1"; echo "$1" > "$CRES/$HT.rc"; exit "$1"; }
cmb_guard_common || finish 2
for f in "$WT/terminal/serve/server.py" "$WT/bench/corpus/src"; do [ -e "$f" ] || { say "ERROR: $f missing"; finish 2; }; done
mkdir -p "$HD"
{ date; "$BIN" --version 2>&1 | head -1; sha256sum "$BIN" "$STOCK_BIN"; rocm-smi --showproductname --showmeminfo vram 2>&1 | grep -E "Card Series|Total Memory|Used Memory" | head -4; uname -r; readlink -f "$MODEL"; readlink -f "$DF2"; echo "arms [$ARMS] points [$POINTS] reps $REPS gen $GEN"; } > "$HD/$HT-env.txt" 2>&1
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap 'stop_srv' EXIT INT TERM
rc_all=0; seen_stock=0; done_arms=""
for arm in $ARMS; do
  name=$arm
  if [ "$arm" = stock ]; then seen_stock=$((seen_stock + 1)); [ $seen_stock -ge 2 ] && name=stocklate; fi
  cmb_arm_def "$arm" || { say "unknown arm $arm"; rc_all=1; continue; }
  tag=$HT-$INK_MODEL-$DRAFT-$name
  EXE=$BIN
  [ -f "$HD/$tag.done" ] && { say "arm $name: already done ($tag.done): skipped"; done_arms="$done_arms $name"; continue; }
  CFG=$HD/$tag.config.json
  "$PYV" -I - "$CFG" "$EXE" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$DRAFT" "$HD/$tag.engine.log" "$INK_MODEL" "$AARGS" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname, extra = sys.argv[1:14]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision] + extra.split(),
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $name ($DRAFT): env [$AENV] args [$AARGS]"
  cd "$WT" || finish 2
  env $AENV STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$HD/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$HD/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $name: server not ready: $(tail -5 "$HD/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; rc_all=1; continue; fi
  miss=$(proofs_missing "$AGREPL" "$HD/$tag.engine.log" "$HD/$tag.server.log")
  if [ -n "$miss" ]; then say "arm $name INERT: proof line(s) $miss not in the logs: not measured"; echo "INERT $miss" > "$HD/$tag.inert"; stop_srv; rc_all=1; continue; fi
  grep -h -E "STRATA_INK_|\[kv\]|drafting|DFlash" "$HD/$tag.engine.log" "$HD/$tag.server.log" 2>/dev/null | head -14 | cut -c1-260
  "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$INK_PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$DRAFT-$name" --out "$HD/$tag.json" 2>&1 | tee "$HD/$tag.txt"
  [ -s "$HD/$tag.json" ] && ! grep -q '"error"' "$HD/$tag.json" && { touch "$HD/$tag.done"; done_arms="$done_arms $name"; } || rc_all=1
  stop_srv
  sleep 15
done
names=""; ss=0; for a in $ARMS; do n=$a; if [ "$a" = stock ]; then ss=$((ss + 1)); [ $ss -ge 2 ] && n=stocklate; fi; names="$names $n"; done
"$PYV" -I "$IKCMB/ink_cmb_summary.py" --dir "$HD" --prefix "$HT-$INK_MODEL-$DRAFT-" --arms "$names" --out "$CRES/$HT-summary.txt" || rc_all=1
say "summary: $CRES/$HT-summary.txt"
finish $rc_all
