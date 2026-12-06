#!/bin/sh
# ink_bench_http.sh (stage inkbasehttp): the stock launch as `strata launch` does it, measured over HTTP with real source-text prompts (comparable with the third-party
# numbers of issue #7032: SQ-10 / 7900 XT ~85 tok/s short, 55.9 at 29.5K, 33.1 at 118K).  tools/pancake/abtest.py cannot drive this engine (it reads the Qwen engine's log line
# "prompt N tokens ... read in ... ms (X tok/s)", which strata-inkling / its server never write), so: per arm a FRESH server (python terminal/serve/server.py --engine strata
# --config <run config>, the program `strata launch` starts), bench_ink.py against it (SSE timing + usage), server stopped.  A run config is generated per arm in the shape
# setup.install_inkling2 writes: exe, args (--native --max-context 131072 --vram-experts-gb 9.81 --vision <shard>), tokenizer dir, arch inkling2_loop, backend hip, drafting off|dflash2|auto,
# parallel 1.  No --kv (= auto = FP16 on HIP).  STRATA_TUNED_FLAGS=0 (as abtest: no per-hardware flag layer between the arm and the engine; those profiles are for the Qwen engine anyway).
# Arms (INK_ARMS, default "off dflash2"):  off = stock with drafting off;  dflash2 = drafting forced on (the engine adds --draft dflash2 --draft-beam 1 --draft-adapt; the file
# dflash2.safetensors beside the pack);  auto = `strata launch` default (a probe at the first start decides; it starts the engine itself: slow).
# Env: INK_MODEL (SQ-10), INK_PORT (8099), INK_POINTS ("short,edit,4096,16384,32768,65536,118000"), INK_REPS (3), INK_GEN (256).
# Output: $RES/inkhttp-<model>-<arm>.json / .txt, server log $RES/inkhttp-<model>-<arm>.server.log.  Last line: INKBASEHTTP_DONE rc=N.   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_ARMS:-"off dflash2"}; POINTS=${INK_POINTS:-"short,edit,4096,16384,32768,65536,118000"}; REPS=${INK_REPS:-3}; GEN=${INK_GEN:-256}
finish() { echo "INKBASEHTTP_DONE rc=$1"; echo "$1" > "$RES/inkbasehttp.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
for f in "$MODEL" "$VISION" "$DF2" "$TOK/vocab.json" "$WT/terminal/serve/server.py" "$WT/bench/corpus/src"; do [ -e "$f" ] || { say "ERROR: $f missing"; finish 2; }; done
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap 'stop_srv' EXIT INT TERM
rc_all=0
for arm in $ARMS; do
  case $arm in off) DRAFT=off;; dflash2) DRAFT=dflash2;; auto) DRAFT=auto;; *) say "unknown arm $arm"; continue;; esac
  tag=inkhttp-$INK_MODEL-$arm
  [ -f "$RES/$tag.done" ] && { say "arm $arm: already done ($tag.done): skipped (delete the marker to repeat)"; continue; }
  CFG=$RES/$tag.config.json
  "$PYV" -I - "$CFG" "$BIN" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$DRAFT" "$RES/$tag.engine.log" "$INK_MODEL" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, draft, log, mname = sys.argv[1:13]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision],
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": draft, "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $arm: server start (config $CFG)"
  cd "$WT" || finish 2
  STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$RES/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$RES/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $arm: server not ready ($(( $(date +%s) - t0 )) s): $(tail -5 "$RES/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; rc_all=1; continue; fi
  say "arm $arm: ready after $(( $(date +%s) - t0 )) s"
  grep -E "\[kv\]|drafting|DFlash|dflash|placement|vram|experts" "$RES/$tag.server.log" "$RES/$tag.engine.log" 2>/dev/null | head -12 | cut -c1-260
  rocm-smi --showmeminfo vram 2>&1 | grep -E "Total Memory|Used Memory" | head -2
  "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$INK_PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$arm" --out "$RES/$tag.json" 2>&1 | tee "$RES/$tag.txt"
  rocm-smi --showmeminfo vram 2>&1 | grep -E "Used Memory" | head -1
  [ -s "$RES/$tag.json" ] && ! grep -q '"error"' "$RES/$tag.json" && touch "$RES/$tag.done" || rc_all=1
  stop_srv
  sleep 15
done
say "summary files: $RES/inkhttp-$INK_MODEL-*.txt"
finish $rc_all
