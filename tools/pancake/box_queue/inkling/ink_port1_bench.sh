#!/bin/sh
# ink_port1_bench.sh (stage inkport1bench): the ink-port1 arms over HTTP, like ink_bench_http.sh (fresh server per arm, bench_ink.py, SQ-10, drafting off, FP16 KV auto), one env set per arm.
# Box job, NOT RUN (PC session 2026-12-03).  Spec of the arms: bench/specs/1201-ink2-mini-port1.json (abtest.py cannot drive this engine: its engine-launch section is a TODO there, this script is the launcher).
# Arms (INK_ARMS, default all):  stock       the ink-port1 build, no switch
#                                stock-old   the binary kept before the build (strata-inkling.before-port1): the build-state control
#                                sync-h2d    STRATA_INK_SYNC_H2D=1
#                                dec8 dec16  STRATA_INK_DEC_SPLITS=8 / 16 (from position 8192 on)
#                                dec16-allctx  STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_SPLITS_MIN_CTX=0
#                                gfx11fast   STRATA_INK_GFX11_FAST=1
#                                all         sync-h2d + dec16 + gfx11fast
# Cases = the points: short, edit (decode tok/s), 32768 (prefill + decode after a 32K read = longdec32k), 65536 (long64k), 100000 (long100k); INK_POINTS / INK_REPS / INK_GEN override.
# Per arm: $RES/inkport1-<arm>.json / .txt (bench_ink.py), .server.log, .engine.log, .proof.txt (the proof lines found in the logs: an arm with 0 proof lines did not run its switch).
# Order: stock first, stock again at the end (base-late: drift check, name stock-late), the others in between.  Last line: INKPORT1BENCH_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
ARMS=${INK_ARMS:-"stock stock-old sync-h2d dec8 dec16 dec16-allctx gfx11fast all stock-late"}
POINTS=${INK_POINTS:-"short,edit,32768,65536,100000"}; REPS=${INK_REPS:-2}; GEN=${INK_GEN:-256}
finish() { echo "INKPORT1BENCH_DONE rc=$1"; echo "$1" > "$RES/inkport1bench.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -x "$BIN.before-port1" ] || { say "ERROR: $BIN.before-port1 missing (run the inkport1make stage first)"; finish 2; }
for f in "$MODEL" "$VISION" "$TOK/vocab.json" "$WT/terminal/serve/server.py" "$WT/bench/corpus/src" "$IK/bench_ink.py"; do [ -e "$f" ] || { say "ERROR: $f missing"; finish 2; }; done
SRV=""
stop_srv() { if [ -n "$SRV" ] && kill -0 "$SRV" 2>/dev/null; then kill -TERM "$SRV" 2>/dev/null; i=0; while kill -0 "$SRV" 2>/dev/null && [ $i -lt 60 ]; do sleep 2; i=$((i + 1)); done; kill -KILL "$SRV" 2>/dev/null; fi; SRV=""; }
trap 'stop_srv' EXIT INT TERM
rc_all=0
for arm in $ARMS; do
  EXE=$BIN; ENVS=""; PROOF="dispatch guard: max_prefill_chunk"
  case $arm in
    stock|stock-late) ;;
    stock-old) EXE=$BIN.before-port1;;
    sync-h2d) ENVS="STRATA_INK_SYNC_H2D=1"; PROOF="STRATA_INK_SYNC_H2D=1: per-batch descriptors";;
    dec8) ENVS="STRATA_INK_DEC_SPLITS=8"; PROOF="STRATA_INK_DEC_SPLITS=8: decode attention";;
    dec16) ENVS="STRATA_INK_DEC_SPLITS=16"; PROOF="STRATA_INK_DEC_SPLITS=16: decode attention";;
    dec16-allctx) ENVS="STRATA_INK_DEC_SPLITS=16 STRATA_INK_DEC_SPLITS_MIN_CTX=0"; PROOF="STRATA_INK_DEC_SPLITS=16: decode attention";;
    gfx11fast) ENVS="STRATA_INK_GFX11_FAST=1"; PROOF="STRATA_INK_GFX11_FAST=1: Strix Halo fast set";;
    all) ENVS="STRATA_INK_SYNC_H2D=1 STRATA_INK_DEC_SPLITS=16 STRATA_INK_GFX11_FAST=1"; PROOF="STRATA_INK_GFX11_FAST=1: Strix Halo fast set";;
    *) say "unknown arm $arm"; continue;;
  esac
  tag=inkport1-$arm
  [ -f "$RES/$tag.done" ] && { say "arm $arm: already done ($tag.done): skipped (delete the marker to repeat)"; continue; }
  CFG=$RES/$tag.config.json
  "$PYV" -I - "$CFG" "$EXE" "$MODEL" "$VISION" "$VRAM_EXPERTS_GIB" "$TOK" "$WT" "$INK_ROCM" "$INK_PORT" "$RES/$tag.engine.log" "$INK_MODEL" <<'PY'
import json, sys
out, exe, model, vision, vexp, tok, wt, rocm, port, log, mname = sys.argv[1:12]
cfg = {"exe": exe, "args": ["--native", model, "--max-context", "131072", "--vram-experts-gb", vexp, "--vision", vision],
       "cwd": wt, "tokenizer": tok, "model_name": "inkling-2-mini-" + mname.lower(), "arch": "inkling2_loop", "log": log,
       "lib_dirs": [rocm + "/lib"], "port": int(port), "drafting": "off", "parallel": 1, "backend": "hip", "open_browser": False}
json.dump(cfg, open(out, "w"), indent=1)
PY
  say "== arm $arm: env '$ENVS' exe $(basename $EXE)"
  cd "$WT" || finish 2
  env $ENVS STRATA_TUNED_FLAGS=0 "$PYV" terminal/serve/server.py --engine strata --config "$CFG" --port "$INK_PORT" > "$RES/$tag.server.log" 2>&1 &
  SRV=$!
  t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1500 ]; do
    grep -q "ready: http" "$RES/$tag.server.log" 2>/dev/null && { ready=1; break; }
    kill -0 "$SRV" 2>/dev/null || break
    sleep 3
  done
  if [ $ready -ne 1 ]; then say "FAIL arm $arm: server not ready ($(( $(date +%s) - t0 )) s): $(tail -5 "$RES/$tag.server.log" | tr '\n' ' ' | cut -c1-400)"; stop_srv; rc_all=1; continue; fi
  say "arm $arm: ready after $(( $(date +%s) - t0 )) s"
  grep -h -E "STRATA_INK_(SYNC_H2D|DEC_SPLITS|GFX11_FAST)|ignored on GPU|dispatch guard|\[ink-halo\]" "$RES/$tag.server.log" "$RES/$tag.engine.log" 2>/dev/null | cut -c1-300 > "$RES/$tag.proof.txt"
  n=$(grep -c -F "$PROOF" "$RES/$tag.proof.txt"); say "arm $arm: proof lines '$PROOF': $n (0 = INERT, not a result)"; head -6 "$RES/$tag.proof.txt"
  rocm-smi --showmeminfo vram 2>&1 | grep -E "Used Memory" | head -1
  "$PYV" -I "$IK/bench_ink.py" --url "http://127.0.0.1:$INK_PORT" --corpus "$WT/bench/corpus/src" --points "$POINTS" --reps "$REPS" --gen "$GEN" --label "$arm" --out "$RES/$tag.json" 2>&1 | tee "$RES/$tag.txt"
  grep -c -E "HIP error|hipError|fault|NaN" "$RES/$tag.engine.log" "$RES/$tag.server.log" 2>/dev/null | head -2
  [ -s "$RES/$tag.json" ] && ! grep -q '"error"' "$RES/$tag.json" && touch "$RES/$tag.done" || rc_all=1
  stop_srv
  sleep 15
done
say "summary files: $RES/inkport1-*.txt  (proof: $RES/inkport1-*.proof.txt)"
finish $rc_all
