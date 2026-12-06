#!/bin/sh
# ink_selfcheck.sh (stage inkcheck): smoke test of the Inkling engine on the downloaded SQ-10 (INK_MODEL=SQ-15 for the other pack).
#  1 --version, --info (model + vision + DFlash2 beside it)    2 --selfcheck --verify-hash (backend self-test, SHA-256 of sections 0..5 of the pack)
#  3 a 64-token GREEDY generation twice (CLI mode: the engine's built-in 10-token prompt, prints the 64 token ids; the two runs must be identical; >= 3 distinct ids)
#  4 --bench prompt 512 / gen 64, DFlash2 off and on (a first tok/s sanity line)    5 the tokenizer dir of the HTTP bench.
# The launch flags are the stock ones (see ink_bench_native.sh header): --max-context, --vram-experts-gb, --draft off|dflash2 (+ --draft-beam 1 --draft-adapt), no --kv (= auto).
# Last line: INKCHECK_DONE rc=N (0 = all passed).   Box job, NOT RUN (PC session 2026-12-03).
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/ink_common.sh
finish() { echo "INKCHECK_DONE rc=$1"; echo "$1" > "$RES/inkcheck.rc"; exit "$1"; }
[ -x "$BIN" ] || { say "ERROR: $BIN missing (stage inkbuild)"; finish 2; }
for f in "$MODEL" "$VISION" "$DF2" "$OUT/tokenizer.json"; do [ -s "$f" ] || { say "ERROR: $f missing (stage inkdl)"; finish 2; }; done
for f in "$MODEL" "$VISION" "$DF2"; do [ -f "$f.ok" ] || { say "ERROR: $f was not verified by inkdl (no .ok marker)"; finish 2; }; done
T="timeout -k 30"
rc=0
say "== 1 version / info"
$T 60 "$BIN" --version 2>&1
$T 120 "$BIN" --info "$MODEL" --vision "$VISION" 2>&1 | cut -c1-600 | tee "$RES/ink_info.txt"
say "== 2 selfcheck --verify-hash"
$T 900 "$BIN" --selfcheck --native "$MODEL" --verify-hash --max-context 8192 --draft off 2>&1 | tee "$RES/ink_selfcheck.txt" | tail -15
grep -q "\[selfcheck\] PASS" "$RES/ink_selfcheck.txt" || { say "SELFCHECK FAILED"; rc=1; }
say "== 3 64-token greedy x2"
for i in 1 2; do
  $T 900 "$BIN" --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --gen 64 --temp 0 > "$RES/ink_gen$i.out" 2> "$RES/ink_gen$i.err"
  echo "run $i rc=$?: $(head -c 300 "$RES/ink_gen$i.out")"
  tail -3 "$RES/ink_gen$i.err" | cut -c1-240
done
if cmp -s "$RES/ink_gen1.out" "$RES/ink_gen2.out"; then say "greedy runs identical"; else say "WARNING: greedy runs differ (non-deterministic; note it, not a stop)"; fi
nd=$(tr ',' '\n' < "$RES/ink_gen1.out" | sort -u | wc -l); nt=$(tr ',' '\n' < "$RES/ink_gen1.out" | wc -l)
say "run 1: $nt tokens, $nd distinct ids"
[ "$nt" -ge 8 ] && [ "$nd" -ge 3 ] || { say "SMOKE FAILED: too few or degenerate tokens"; rc=1; }
say "== 4 bench 512/64, drafter off then on"
$T 900 "$BIN" --bench --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft off --prompt-len 512 --gen 64 2>&1 | grep -E "^\[bench\]|\[kv\]|\[ink|error|FAIL" | cut -c1-300
$T 900 "$BIN" --bench --native "$MODEL" --max-context 8192 --vram-experts-gb "$VRAM_EXPERTS_GIB" --draft dflash2 --draft-beam 1 --draft-adapt --prompt-len 512 --gen 64 2>&1 | grep -E "^\[bench\]|\[kv\]|DFlash|drafter|error|FAIL" | cut -c1-300
say "== 5 tokenizer dir"
ink_make_tok && ls "$TOK" | head || { say "tokenizer dir FAILED"; rc=1; }
finish $rc
