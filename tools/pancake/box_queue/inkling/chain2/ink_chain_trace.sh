#!/bin/sh
# ink_r2_trace.sh (stage inkr2trace): collect expert routing traces with STRATA_INK_ROUTE_TRACE (ink-r2) and run the looped-core analyser on them.  Box job, NOT RUN (PC session 2026-12-03).
# Runs (fresh process each, drafting off so every step is a one-token step the trace covers): cli = 512 greedy tokens from the built-in prompt; ctx = --bench with a 3000-token synthetic prompt
# (prefill chunks are NOT traced: more than 16 rows) and 256 decode steps.  A real-text trace needs a prompt file: run the server arm of the task gate with the same env (follow-up).
# Output: $RES/inkr2-trace-<model>/{cli,ctx}.trace + .stats.json + $RES/inkr2-trace-<model>.txt (summary).  Last line: INKR2TRACE_DONE rc=N.
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
LOGD=$RES/inkr2-trace-$INK_MODEL; OUTF=$RES/inkr2-trace-$INK_MODEL.txt
finish() { echo "INKR2TRACE_DONE rc=$1"; echo "$1" > "$RES/inkr2trace.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing"; finish 2; }
[ -f "$MODEL.ok" ] || { say "ERROR: pack not verified (stage inkdl)"; finish 2; }
grep -q "STRATA_INK_ROUTE_TRACE=%s" "$BIN" || { say "ERROR: $BIN has no ink-r2 code (stage inkbuildall)"; finish 2; }
pack_where
mkdir -p "$LOGD"; : > "$OUTF"; rm -f "$LOGD/cli.trace" "$LOGD/ctx.trace"
T="timeout -k 30"
env STRATA_INK_ROUTE_TRACE="$LOGD/cli.trace" $T 1500 "$BIN" --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --gen 512 --temp 0 > "$LOGD/cli.out" 2> "$LOGD/cli.err"; echo "cli rc=$?" | tee -a "$OUTF"
env STRATA_INK_ROUTE_TRACE="$LOGD/ctx.trace" $T 2400 "$BIN" --bench --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len 3000 --gen 256 > "$LOGD/ctx.out" 2> "$LOGD/ctx.err"; echo "ctx rc=$?" | tee -a "$OUTF"
grep -q "STRATA_INK_ROUTE_TRACE=" "$LOGD/cli.err" || { say "INERT: no proof line"; finish 1; }
rc=0
for t in cli ctx; do
  [ -s "$LOGD/$t.trace" ] || { say "empty trace $t"; rc=1; continue; }
  python3 "$IKC/ink_route_trace.py" "$LOGD/$t.trace" --json "$LOGD/$t.stats.json" > "$LOGD/$t.stats.txt" 2>&1 || rc=1
  echo "== $t: $(grep -c '^R ' "$LOGD/$t.trace") rows" | tee -a "$OUTF"; cat "$LOGD/$t.stats.txt" >> "$OUTF"
done
finish $rc
