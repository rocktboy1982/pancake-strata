#!/bin/sh
# ink_all_gate.sh (NOT a queued stage; run by hand after inkallparity: INK_ALL_GATE): the quality side of the merged not-bit-exact Inkling arms: gqa (GQA_SHARED), best (DEC_FUSE 63 + GQA_SHARED), lossy (best + KV_INT8), ecapbest (best + VERIFY_ECAP=2 + DF2_KV_COST, DFlash 2 verify windows: the only place the verify cap and the verify-window GQA kernels run).  Adapted from ink_cap_gate.sh (needs $IKC/ink_cap_gate.py from the ink-cap package).  Arm names: ink_all_arms.sh.
# WHAT EXISTS for Inkling-2-Mini (read from the tree, 2026-12-03): the token-forcing gate (quality_gate.py + force_check.py, set.json / set-v2.json) is built for the Qwen engine (Qwen token ids, the Qwen
# server's forced-token path, VOCAB 248320): it cannot score this engine.  The Inkling engine has --kld-eval (KL against a reference-logit file, prefill rows) and --tail-kl (teacher-forced KL of
# set_tail_skip configurations in ONE process): both feed chunks through forward_batch, i.e. NOT through the tree-verify window, so they never run the verify-window cap; STRATA_INK_KV_INT8 would be
# visible to --kld-eval (the K/V of a prefill are stored int8 and read back) but only as a separate process per setting (an env switch).  The task gate (task_gate.py, bench/tasks/default.json: 8
# code_edit, 7 tool_call, 3 qa tasks, graded by test / schema / regex) talks to any OpenAI server: usable as is (run_tasks against a running server).
# WHAT THIS STAGE DOES (and what it does not): per arm one fresh server (as ink_cap_http.sh), then ink_cap_gate.py:
#   1. greedy AGREEMENT: the same fixed prompts at temperature 0 (the 18 task prompts + 6 long source-text prompts), each arm's text against the stock text: common-prefix length and exact-match rate;
#      the stock arm runs TWICE (stock, stock2): the run-to-run floor (the engine is deterministic run to run on a quiet card, so stock vs stock2 should agree 100%; a lower figure is the noise to judge against);
#   2. the TASK gate (task_gate.run_tasks, thinking off, temperature 0.2, seeds 1000 + rep, REPS reps): pass rate with a Wilson interval per arm, report by task_gate.py --from-runs.
# NOT DONE (needs code on the PC, written as a lead, not here): a window-forcing KL harness (feed a corpus through tree-verify windows of 5..12 rows with the cap on / off in one process and compare the row logits).
# Decision rule (proposal): ECAP n is KEPT only if agreement >= the stock-vs-stock2 floor minus 2 points on the 24 prompts AND the task pass rate is not below stock's by more than the 0.05 margin of task_gate
# AND the stage inkcaphttp shows a speed gain at the affected windows; INT8 KV the same, with the long-prompt agreement read at 32K..118K.  A switch that fails stays default off (it is anyway).
# Arms: INK_ARMS ("stock stock2 ecap1 ecap2 ecap3 int8 gqa").  Env: INK_DRAFT (dflash2: the cap needs verify windows), INK_REPS (3), INK_DEV = a checkout of the dev line on the box with tools/pancake/task_gate.py and
# bench/tasks/default.json (default $D/dev; the stage refuses to run when it is missing).  Output $RES/inkallgate-<arm>.json + report $RES/inkallgate.report.txt.  Last line: INKALLGATE_DONE rc=N.   Box job, NOT RUN.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain/ink_chain_common.sh
. $IKC/ink_chain_arms.sh
DRAFT=${INK_DRAFT:-dflash2}; ARMS=${INK_ARMS:-"stock stock2 gqa best lossy ecapbest"}; REPS=${INK_REPS:-3}; DEV=${INK_DEV:-$D/devwt}
finish() { echo "INKALLGATE_DONE rc=$1"; echo "$1" > "$RES/inkallgate.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
for f in "$MODEL" "$VISION" "$DF2" "$TOK/vocab.json" "$WT/terminal/serve/server.py" "$DEV/tools/pancake/task_gate.py" "$DEV/bench/tasks/default.json" "$IKC/ink_cap_gate.py"; do [ -e "$f" ] || { say "ERROR: $f missing"; finish 2; }; done
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap 'stop_srv' EXIT INT TERM
rc_all=0
for arm in $ARMS; do
  base=$arm; [ "$arm" = stock2 ] && base=stock
  arm_def "$base" || { say "unknown arm $arm"; continue; }
  tag=inkallgate-$arm
  [ -f "$RES/$tag.done" ] && { say "arm $arm: already done: skipped"; continue; }
  CFG=$RES/$tag.config.json
  "$PYV" -I - "$CFG" "$BIN" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$DRAFT" "$RES/$tag.engine.log" "$INK_MODEL" "$AARGS" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname, extra = sys.argv[1:14]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision] + extra.split(),
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $arm: env [$AENV]"
  cd "$WT" || finish 2
  env $AENV STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$RES/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$RES/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $arm: server not ready"; stop_srv; rc_all=1; continue; fi
  if [ -n "$AGREP" ] && ! grep -q -F "$AGREP" "$RES/$tag.engine.log" "$RES/$tag.server.log" 2>/dev/null; then say "arm $arm INERT: proof line missing: not judged"; stop_srv; rc_all=1; continue; fi
  "$PYV" -I "$IKC/ink_cap_gate.py" run --url "http://127.0.0.1:$INK_PORT" --label "$arm" --out "$RES/$tag.json" --dev "$DEV" --corpus "$WT/bench/corpus/src" --reps "$REPS" --runs-dir "$RES/inkallgate-runs" 2>&1 | tee "$RES/$tag.txt"
  [ -s "$RES/$tag.json" ] && touch "$RES/$tag.done" || rc_all=1
  stop_srv
  sleep 15
done
"$PYV" -I "$IKC/ink_cap_gate.py" report --dir "$RES" --dev "$DEV" --runs-dir "$RES/inkallgate-runs" --arms "$ARMS" | tee "$RES/inkallgate.report.txt"
finish $rc_all
