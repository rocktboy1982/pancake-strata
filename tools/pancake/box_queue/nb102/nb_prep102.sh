#!/bin/sh
# nb_prep102.sh   (stage nbprep102)   PC-written 2026-12-05, NOT RUN on the box.   No GPU, no build: file work + checks, about 1 minute.
# Makes the ROCm 10.2 tests possible (owner 2026-12-05: 'Remove ROCm 10.0 from the tests: run everything on ROCm 10.2'; nothing is uninstalled, core-10.0 stays):
#   1. audit of the nb102 package on the BOX (sh -n of every script, py_compile of every python file),
#   2. the three 10.2 builds must be usable (nbmake-pos27-102, nbmake-dev27-102, nbmake-up27-102: rc 0 and NB_USABLE ... usable=1),
#   3. REGENERATES env-pos27-102.sh env-dev27-102.sh env-up27-102.sh with nb102/nb_env.sh (10.2 libs + STRATA_ROCM_ROOT + INK_ROCM; replaces only files whose first line says nb_env.sh generated them),
#   4. harness: harn102.py apply on $D/pos27wt (P1: the positives harness hard-codes LD_LIBRARY_PATH=core-10.0; P2 on both trees: the preset env STRATA_HIPBLASLT_TUNING names the 10.0-key table 100401, which cannot load on 10.2) and on $D/dev27wt (P2 only: P1 is native there),
#   5. tuning folders: stock table 32 rows (its own), pos27 / dev27 73 rows, same file as the tree's terminal/tools/hip/gfx1100-hipblaslt-100500.txt, no .disabled copy as .txt,
#   6. runtime without a GPU: core-10.2 carries libhipblaslt 1.5 (= key 100500); ldd of each 10.2 binary with the 10.2 library path resolves every ROCm library under core-10.2.
# rc 0 = ready.  2 = a guard failed (nothing changed unless step 3/4 already ran: they are idempotent).  Result: results/nbprep102.rc, log results/nb/nbprep102.log.  Last line NBPREP102_DONE rc=N
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=nbprep102; RCNAME=$STAGE
PY=${NB_PY:-python3}
RC=0
bad() { say "FAIL: $*"; RC=2; }
# 1. audit
for f in "$N"/*.sh; do sh -n "$f" 2>/dev/null || bad "sh -n $f"; done
for f in "$N"/*.py; do "$PY" -I -c "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')" "$f" 2>/dev/null || bad "python compile $f"; done
for f in "$N"/*.sh "$N"/*.py; do [ "$(grep -c "$(printf '\r')" "$f")" = 0 ] || bad "CR characters in $f (LF only)"; done
say "audit of $N done (sh -n / compile / LF)"
# 2. builds
for t in pos27-102 dev27-102 up27-102; do
  [ "$(cat "$R/nbmake-$t.rc" 2>/dev/null)" = 0 ] && grep -q "NB_USABLE tag=$t .*usable=1" "$NR/nbmake-$t.log" 2>/dev/null || bad "nbmake-$t is not rc 0 / not USABLE"
  [ -x "$D/build-$t/strata" ] || bad "build-$t/strata missing"
done
[ $RC = 0 ] || { say "builds not ready: stop"; finish $RC; }
# 3. env files
for t in pos27-102 dev27-102 up27-102; do
  sh "$N/nb_env.sh" "$t" || bad "nb_env.sh $t"
  ( . "$D/env-$t.sh" >/dev/null 2>&1 && [ "$STRATA_ROCM_ROOT" = /opt/rocm/core-10.2 ] && [ "$INK_ROCM" = /opt/rocm/core-10.2 ] && [ "$ROCM_PATH" = /opt/rocm/core-10.2 ] && [ "${LD_LIBRARY_PATH%%:*}" = /opt/rocm/core-10.2/lib ] ) || bad "env-$t.sh does not export the 10.2 runtime when sourced"
  grep -c "core-10\.0" "$D/env-$t.sh" | sed "s/^/env-$t.sh: lines naming core-10.0: /" | tee -a "$NR/$STAGE.log"
done
# 4. harness
"$PY" "$N/harn102.py" apply --tree "$D/pos27wt" || bad "harn102.py apply pos27wt"
"$PY" "$N/harn102.py" check --tree "$D/pos27wt" || bad "pos27wt harness not patched"
"$PY" "$N/harn102.py" apply --tree "$D/dev27wt" || bad "harn102.py apply dev27wt (P2 only: dev has P1 natively)"
"$PY" "$N/harn102.py" check --tree "$D/dev27wt" || bad "dev27wt harness not patched (P1 + P2)"
# 5. tuning folders
rows() { grep -v '^#' "$1" | grep -vc TUNING_V; }
T_UP=$D/build-up27-102/tuning/gfx1100-hipblaslt-100500.txt; T_POS=$D/build-pos27-102/tuning/gfx1100-hipblaslt-100500.txt; T_DEV=$D/build-dev27-102/tuning/gfx1100-hipblaslt-100500.txt
for f in "$T_UP" "$T_POS" "$T_DEV"; do [ -f "$f" ] || bad "missing $f"; done
if [ -f "$T_UP" ] && [ -f "$T_POS" ] && [ -f "$T_DEV" ]; then
  say "tables (key 100500): stock $(rows "$T_UP") rows  pos27 $(rows "$T_POS") rows  dev27 $(rows "$T_DEV") rows"
  [ "$(rows "$T_UP")" = 32 ] || say "NOTE stock table is not 32 rows ($(rows "$T_UP")): read it, the plan expected the v0.2.27 tag's 32-row file"
  [ "$(rows "$T_POS")" = 73 ] || bad "pos27 table is not 73 rows ($(rows "$T_POS"))"
  [ "$(rows "$T_DEV")" = 73 ] || bad "dev27 table is not 73 rows ($(rows "$T_DEV"))"
  cmp -s "$T_POS" "$D/pos27wt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt" || bad "pos27 table differs from the tree file"
  cmp -s "$T_UP" "$D/up27wt/terminal/tools/hip/gfx1100-hipblaslt-100500.txt" || bad "stock table differs from the tree file"
  sha256sum "$T_UP" "$T_POS" "$T_DEV" | tee -a "$NR/$STAGE.log"
fi
for t in up27-102 pos27-102 dev27-102; do ls "$D/build-$t/tuning" 2>/dev/null | grep -E '\.disabled$|nightly' && bad "build-$t/tuning holds a nightly / disabled table"; done
# 6. runtime
ls /opt/rocm/core-10.2/lib | grep -E '^libhipblaslt\.so\.1\.5' >/dev/null || bad "core-10.2 has no libhipblaslt.so.1.5 (key 100500)"
for t in up27-102 pos27-102 dev27-102; do
  LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ldd "$D/build-$t/strata" > "$NR/$STAGE.ldd-$t.txt" 2>&1
  for lib in libamdhip64 libhipblaslt libhsa-runtime64 librocblas libamd_comgr; do
    line=$(grep "$lib" "$NR/$STAGE.ldd-$t.txt" | head -1); [ -n "$line" ] || continue
    rp=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
    case "$rp" in /opt/rocm/core-10.2/*) ;; *) bad "ldd build-$t: $lib -> $rp (not under core-10.2)";; esac
  done
done
say "NBPREP102 checks done rc=$RC"
echo "NBPREP102_DONE rc=$RC"; finish $RC
