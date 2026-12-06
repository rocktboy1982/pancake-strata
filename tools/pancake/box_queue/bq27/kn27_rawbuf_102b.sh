#!/bin/sh
# kn27_rawbuf_102.sh = tools/pancake/box_chains/kn27-rawbuf.v1.sh of port/v0227-kernels (head 4ca56401b) with THREE box-queue edits (2026-12-06): (1) ROCm core-10.0 -> core-10.2 (hipcc, LD_LIBRARY_PATH),
#   (2) BLD default build-kn27 -> build-kn27-102 (the stage kn27mk configures and builds it with the 10.2 recipe; the original had no configure step), (3) a ldd gate: the parity binary must resolve its ROCm libraries under core-10.2, else part A is skipped.
#   2026-12-06 (kn27rb2): part B prints the --time table into the log and reports VOID (never KILL) when the timing run fails or prints < 10 rows; the build is the fixed raw-buffer kernels (descriptor = exact row, no read past a block).
#   The original file is not changed.  Runs as the stage line:  sh $D/bq27/kn27_rawbuf_102.sh
# Stage kn27rb: box PARITY + MICROBENCH for the port/v0227-kernels leads (LEADS.md Part L L11 raw-buffer weight loads, L3 iu4 probes).  NEW file; it never edits or
# kills anything, never deletes a file.  IDLE ONLY: refuses (exit 3) while a busy-pattern process runs.  Gate words live only in this file, never in a stage line.
#   sh tools/pancake/box_chains/kn27-rawbuf.v1.sh [SRC_TREE] [BUILD_DIR]
#   SRC_TREE default /home/dan/clone-of-d/pancake-box/leads-test/kn27wt (branch port/v0227-kernels synced with tar xmf, mtimes reset),
#   BUILD_DIR default /home/dan/clone-of-d/pancake-box/leads-test/build-kn27 (HIP, STRATA_BUILD_PROBES=ON not needed: the probes are built with hipcc below).
# Parts, in this order (a failed part is logged and the later parts that depend on it are skipped, nothing is silently dropped):
#   A  build rdna_rawbuf_parity (cmake target) and run it: bitwise equal to the pointer kernels in mode 1 and mode 2, every type / shape / column count.  FAIL = do not run spec 1902.
#   B  rdna_rawbuf_parity --time: us per launch, mode 0 / 1 / 2, weights far outside the Infinity Cache.  VERDICT line: KEEP when some far row is >= 3% faster in mode 1 or 2
#      (the lead's own closing bar), else KILL (spec 1902 is not run).  The ctest host test raw_buffer_test (sub-dword extraction) is run too when its binary exists.
#   C  L3 iu4 probes with hipcc (one translation unit each, no cmake): raw_buffer probe (load flavours, parity and GB/s), int4_wmma --parity-only and a bench shape,
#      int4_moe --parity-only, wmma_rate (iu8 / iu4 / f16 peak).  They decide L3: PARITY lines = the operand layout, the unsigned-B flag of the l pass and the D lane map are
#      what no one has run on a GPU yet (T-854, T-891).
# Output: /home/dan/auto-runs/kn27rb-<timestamp>/ (chain.log, parity.out, time.out, verdict.txt, probes/*.out).  Ends with the line KN27RB_DONE.  Record the numbers in
# TEST_LEDGER.md (the next free T-nnn), never in a new document.
SRC=${1:-/home/dan/clone-of-d/pancake-box/leads-test/kn27wt}
BLD=${2:-/home/dan/clone-of-d/pancake-box/leads-test/build-kn27-102}
TS=$(date +%Y%m%d_%H%M%S)
OUT=/home/dan/auto-runs/kn27rb-$TS
CM=${CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
HIPCC=${HIPCC:-/opt/rocm/core-10.2/bin/hipcc}
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang|[c]c1plus|[c]test|[a]btest.py|[t]ask_[g]ate.py|[r]eplay_turns.py|[q]uality_gate.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[b]ench-sweep|[b]ench-sched|[r]un-queue-us|[w]in-chain[A-Za-z0-9]*\.sh|[r]dna_rawbuf_parity|[w]mma_rate|[i]nt4_wmma|[i]nt4_moe|[r]aw_buffer" >/dev/null; }
if busy; then
  echo "REFUSED $(date +%F_%T): a busy-pattern process is running; the parity / microbench needs an idle GPU. Nothing was done." >&2
  exit 3
fi
mkdir -p "$OUT/probes" || exit 2
L=$OUT/chain.log
say() { echo "$(date +%T) $*" >> "$L"; echo "$*"; }
freekb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
say "START kn27-rawbuf.v1 src=$SRC build=$BLD out=$OUT"
[ -f "$SRC/engine/src/kernels/rdna_rawbuf_parity.cpp" ] || { say "FATAL no rdna_rawbuf_parity.cpp in $SRC: sync port/v0227-kernels first (tar xmf, mtimes reset)"; say "END kn27-rawbuf.v1 (KN27RB_DONE)"; exit 2; }
[ "$(freekb /)" -gt 2097152 ] || { say "SKIPPED: / has less than 2 GB free; nothing deleted"; say "END kn27-rawbuf.v1 (KN27RB_DONE)"; exit 2; }
# ---- A: build + parity
say "A: build rdna_rawbuf_parity (and raw_buffer_test) in $BLD"
nice -n 10 "$CM" --build "$BLD" -j8 --target rdna_rawbuf_parity >> "$L" 2>&1; rc=$?; say "A build exit=$rc"
BIN=$(find "$BLD" -name rdna_rawbuf_parity -type f 2>/dev/null | head -1)
PARITY=skip
LDDBAD=$(ldd "$BIN" 2>/dev/null | grep -E "libamdhip64|libhipblaslt|libhsa-runtime64" | grep -v "/opt/rocm/core-10.2/" | head -2 | tr "
" " ")
[ -z "$LDDBAD" ] || say "A: ldd gate FAILED (a ROCm library outside core-10.2: $LDDBAD): part A skipped"
if [ "$rc" -eq 0 ] && [ -x "$BIN" ] && [ -z "$LDDBAD" ] && ! busy; then
  STRATA_RDNA_Q6K=1 "$BIN" > "$OUT/parity.out" 2>&1; prc=$?
  say "A parity exit=$prc (0 pass, 1 mismatch, 77 skip: no gfx11 device)"
  tail -3 "$OUT/parity.out" | while read -r l; do say "  $l"; done
  [ "$prc" -eq 0 ] && PARITY=pass || PARITY=fail
else say "A skipped (build failed, no binary, or the box became busy)"; fi
TB=$(find "$BLD" -name raw_buffer_test -type f 2>/dev/null | head -1)
[ -x "$TB" ] && { "$TB" > "$OUT/probes/raw_buffer_test.out" 2>&1; say "raw_buffer_test exit=$?"; }
# ---- B: microbench, only when A passed
VERDICT="B skipped (parity $PARITY)"
if [ "$PARITY" = pass ] && ! busy; then
  STRATA_RDNA_Q6K=1 "$BIN" --time > "$OUT/time.out" 2>&1; trc=$?
  say "B time exit=$trc"
  # the table goes into the log row by row (a crash leaves the rows printed so far, the header alone means none)
  while IFS= read -r l; do say "  B| $l"; done < "$OUT/time.out"
  # a row line: type nc m0 m1 m2 m1speed% m2speed% ... ; KEEP when any speed column is >= 3.0 (percent, mode 0 time / mode time - 1)
  NROWS=$(awk '/%/ && NF>=7 { n++ } END { print n+0 }' "$OUT/time.out")
  BEST=$(awk 'BEGIN{m=-1000} /%/ && NF>=7 { a=$6; b=$7; gsub("%","",a); gsub("%","",b); if (a+0>m) m=a+0; if (b+0>m) m=b+0 } END { printf "%.1f", m }' "$OUT/time.out")
  if [ "$trc" -ne 0 ]; then VERDICT="VOID: timing run failed rc $trc after $NROWS table rows (no KEEP / KILL; see time.out)"
  elif [ "$NROWS" -lt 8 ]; then VERDICT="VOID: timing run printed only $NROWS table rows (8 expected: 5 types x nc 4 plus Q6_K, IQ4_XS, IQ3_S at nc 1; no KEEP / KILL)"
  elif awk -v b="$BEST" 'BEGIN{exit !(b>=3.0)}'; then VERDICT="KEEP: best far-row gain $BEST% >= 3% (run spec 1902)"
  else VERDICT="KILL: best far-row gain $BEST% < 3% over $NROWS rows (do not run spec 1902)"; fi
fi
echo "$VERDICT" > "$OUT/verdict.txt"; say "VERDICT $VERDICT"
# ---- C: L3 iu4 probes (independent of A / B; each is one hipcc translation unit)
if [ -x "$HIPCC" ] && ! busy; then
  P=$SRC/tools/pancake/probes
  for n in raw_buffer wmma_rate int4_wmma int4_moe; do
    f=$P/$n.hip.cpp
    [ -f "$f" ] || { say "C: no $f"; continue; }
    "$HIPCC" -O2 --offload-arch=gfx1100 -I"$SRC/engine/include" "$f" -o "$OUT/probes/$n" >> "$L" 2>&1 || { say "C: build $n FAILED"; continue; }
  done
  [ -x "$OUT/probes/raw_buffer" ] && { "$OUT/probes/raw_buffer" > "$OUT/probes/raw_buffer.out" 2>&1; say "C raw_buffer exit=$?"; }
  [ -x "$OUT/probes/wmma_rate" ] && { "$OUT/probes/wmma_rate" > "$OUT/probes/wmma_rate.out" 2>&1; say "C wmma_rate exit=$?"; }
  [ -x "$OUT/probes/int4_wmma" ] && {
    "$OUT/probes/int4_wmma" --parity-only > "$OUT/probes/int4_wmma_parity.out" 2>&1; say "C int4_wmma --parity-only exit=$?"
    "$OUT/probes/int4_wmma" --m 640 --k 2560 --n 512 > "$OUT/probes/int4_wmma_gateup.out" 2>&1; say "C int4_wmma gate/up exit=$?"
    "$OUT/probes/int4_wmma" --m 2560 --k 640 --n 512 --block 128 > "$OUT/probes/int4_wmma_down.out" 2>&1; say "C int4_wmma down exit=$?"
    "$OUT/probes/int4_wmma" --m 640 --k 2560 --n 512 --a4 1 > "$OUT/probes/int4_wmma_a4.out" 2>&1; say "C int4_wmma A4 exit=$?"; }
  [ -x "$OUT/probes/int4_moe" ] && { "$OUT/probes/int4_moe" --parity-only > "$OUT/probes/int4_moe_parity.out" 2>&1; say "C int4_moe --parity-only exit=$?"; }
else say "C skipped (no hipcc at $HIPCC or the box became busy)"; fi
say "END kn27-rawbuf.v1 (KN27RB_DONE)"
