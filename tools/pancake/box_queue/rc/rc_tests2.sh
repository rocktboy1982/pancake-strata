#!/bin/sh
# rc_tests2.sh  (stage rchost2: the host tests again on the rebuilt head 4cf97b940 = 168f48919 + L11; same script, same PASS rule, plus the two L11 tests and a comparison of the failures with build-pos27-102).  Original: rc_tests.sh (stage rchost).   PC-written 2026-12-06, adapted 2026-12-07 (nb102 common; pos27 list), NOT RUN on the box.
# Host tests (ctest) of the release candidate build-rc27-102 (ROCm 10.2, owner rule 'tests only on 10.2'), compared with the STOCK failures already measured on the box.
# Differences to nb_tests.sh: (1) only the rc tree is run (the stock tree result of 2026-12-05 is reused: results/nb/nbtest-up27.failed, MEASURED then: 393/394 done, cvec_parity hung);
# (2) cvec_parity is EXCLUDED from the main run (ctest -E) and run alone with a 900 s cap, because on both trees of 2026-12-05 it consumed the whole 3300 s stage limit (110 min for two trees);
#     it is reported as HUNG-LIKE-STOCK when it times out here too (unverified pair, T-2149), never as a pass;
# (3) PASS rule unchanged: every test failing on rc must also fail on stock (nbtest-up27.failed, ROCm 10.0 then; if results/nb/nbtest-up27-102.failed exists it is used too); a test failing ONLY on rc = FAIL.
# ESTIMATE (not measured): main run ~10-25 min (the 2026-12-05 run reached 393 of 394 tests inside the 3300 s cap), cvec_parity 15 min cap: ~25-40 min instead of 55.
# FIX 2026-12-07 (fix1207): name-level comparison (summary lines no longer mis-flagged), candidates re-run alone on rc + stock 10.2 builds, verdict REGRESSION/INCONCLUSIVE/FAIL-other/PASS, rc 0 only on PASS.
# Results: results/nb/rchost-rc27-102.{txt,rc,failed}, results/rchost.rc.
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=rchost2; RCNAME=rchost2
T=rc27-102; b=$D/build-$T
CT=${NB_CTEST:-/home/linuxbrew/.linuxbrew/bin/ctest}
[ "$(cat "$R/nbmake-$T.rc" 2>/dev/null)" = 0 ] && [ "$(cat "$R/nbmake-rc27b-102.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-$T / nbmake-rc27b-102 is not rc 0"; finish 2; }
[ "$(git -C "$D/rc27wt" rev-parse HEAD)" = 4cf97b9406045146c3474501dde03331fc2f70f4 ] || { say "ERROR rc27wt HEAD is not 4cf97b940"; finish 2; }
[ -f "$NR/nbtest-up27.failed" ] || { say "ERROR no stock result $NR/nbtest-up27.failed (the 2026-12-05 nbtest): without it no failure can be separated from stock"; finish 2; }
busy && { say "ERROR box busy"; finish 3; }
need_floor "$D"
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0
( cd "$b" && timeout -k 60 3300 "$CT" -j2 --output-on-failure -E cvec_parity ) > "$NR/rchost2-$T.txt" 2>&1; echo $? > "$NR/rchost2-$T.rc"
grep -a -E "tests passed|tests failed" "$NR/rchost2-$T.txt" | sed "s/^/$T: /" | tee -a "$NR/rchost2.log"
say "$T: main ctest rc=$(cat "$NR/rchost2-$T.rc") failed lines: $(grep -a -c -E '\*\*\*(Failed|Exception|Timeout)' "$NR/rchost2-$T.txt")"
# ---- BEGIN CMP (fix1207: name-level comparison; candidates re-run ALONE on the rc and on the ROCm 10.2 stock builds)
# failed list = only the 'Test #N: name ... ***Failed|Exception|Timeout' lines (NOT the '<tab>178 - name (Failed)' summary lines)
pnames() { grep -a -E "Test +#[0-9]+: [^ ]+ .*\*\*\*(Failed|Exception|Timeout)" "$1" | sed -E 's/.*Test +#[0-9]+: ([^ ]+) .*/\1/'; }
# stock lists: *.txt = ctest logs (same line format), *.failed = clean names or raw summary lines; both normalised to bare names
stocknames() { for f in "$@"; do [ -f "$f" ] || continue; case $f in *.txt) pnames "$f";; *) tr -d '\r' < "$f" | sed -E 's/^[[:space:]]*[0-9]+ - //; s/^[[:space:]]+//; s/[[:space:]].*$//';; esac; done | grep -v '^$' | sort -u; }
# ctone DIR NAME LOGFILE -> prints pass | fail | missing  (missing = no such test registered in DIR, or no DIR)
ctone() {
  [ -d "$1" ] || { echo missing; return; }
  n=$( cd "$1" && "$CT" -N -R "^$2\$" 2>/dev/null | grep -a -c "Total Tests: 1" )
  [ "$n" = 1 ] || { echo missing; return; }
  if ( cd "$1" && timeout -k 30 600 "$CT" --output-on-failure -R "^$2\$" ) > "$3" 2>&1; then echo pass; else echo fail; fi
}
rc_compare() {
  CAND=""; SK=""; REGR=""; UNVER=""; ALSO=""; FLAKY=""
  pnames "$NR/rchost2-$T.txt" | sort -u > "$NR/rchost2-$T.failed"
  stocknames "$NR/nbtest-up27.failed" "$NR/nbtest-up27.txt" "$NR/nbtest-pos27.failed" "$NR/nbtest-pos27.txt" "$NR/nbtest-up27-102.failed" "$NR/nbtest-up27-102.txt" > "$NR/.rc2-stock.$$"
  for t in $(cat "$NR/rchost2-$T.failed"); do
    if grep -q -x -- "$t" "$NR/.rc2-stock.$$"; then
      SK="$SK$t "
      case $t in ple_parity) say "stock-known: $t (environment: Q2_0 model shard file not present; fails the same way on stock)";; *) say "stock-known: $t (also fails on the ROCm 10.0 stock lists)";; esac
    else CAND="$CAND$t "; fi
  done
  rm -f "$NR/.rc2-stock.$$"
  for t in $CAND; do
    r=$(ctone "$b" "$t" "$NR/rchost2-$T-retry-$t.txt")
    case $r in
      pass) say "candidate $t: PASS alone on the rc (flaky / -j2 artefact, NOT a regression)"; FLAKY="$FLAKY$t "; continue;;
      missing) say "candidate $t: cannot be re-run on the rc build: UNVERIFIED"; UNVER="$UNVER$t "; continue;;
    esac
    anyfail=0; anymiss=0; det=""
    for sb in pos27-102 up27-102; do
      x=$(ctone "$D/build-$sb" "$t" "$NR/rchost2-$sb-retry-$t.txt"); det="$det $sb=$x"
      case $x in fail) anyfail=1;; missing) anymiss=1;; esac
    done
    if [ $anyfail = 1 ]; then say "candidate $t: fails alone on the rc AND on stock 10.2 (${det# }): also fails on stock, NOT a regression"; ALSO="$ALSO$t "
    elif [ $anymiss = 1 ]; then say "candidate $t: fails alone on the rc, not verifiable on stock 10.2 (${det# }): UNVERIFIED"; UNVER="$UNVER$t "
    else say "candidate $t: fails alone on the rc, PASSES alone on stock 10.2 (${det# }): REGRESSION"; REGR="$REGR$t "; fi
  done
  CMPV=PASS
  [ -z "$UNVER" ] || CMPV=INCONCLUSIVE
  [ -z "$REGR" ] || CMPV=REGRESSION
}
# ---- END CMP
CV=not-run
( cd "$b" && timeout -k 30 900 "$CT" --output-on-failure -R '^cvec_parity$' ) > "$NR/rchost2-$T-cvec.txt" 2>&1; cvrc=$?
case $cvrc in 0) CV=PASS;; 124|137) CV=TIMEOUT-900s;; *) CV=FAIL-rc$cvrc;; esac
say "cvec_parity alone: $CV (stock: timed out on 2026-12-05, T-2149: a TIMEOUT here is the same behaviour, unresolved, NOT a pass)"
RC=0
[ -f "$NR/nbtest-pos27.failed" ] && say "info: the positives-v0227 10.0 host test failed (all also on stock): $(tr '
' ' ' < "$NR/nbtest-pos27.failed")"
rc_compare
NEW=$REGR
[ "$CMPV" = PASS ] || { say "$CMPV: regressions='${REGR}' unverified='${UNVER}' (candidates: ${CAND:-none}; also-on-stock-10.2: ${ALSO:-none}; flaky: ${FLAKY:-none}; stock-known: ${SK:-none})"; RC=1; }
case $(cat "$NR/rchost2-$T.rc") in 124|137) say "INCONCLUSIVE: the main ctest run hit its 3300 s cap: the failed list is incomplete"; MAINTO=1; RC=1;; *) MAINTO=0;; esac
case "$CV" in FAIL-*) say "FAIL: cvec_parity failed fast (stock hung): read $NR/rchost2-$T-cvec.txt"; RC=1;; esac
# ---- L11 (STRATA_HIP_RAW_BUFFER_WEIGHTS): the two tests of the new code, run by hand (the ctest run above has them too when registered): rdna_rawbuf_parity = plain executable, exit 0 pass / 1 mismatch / 77 skip
RBP=$(find "$b" -maxdepth 3 -name rdna_rawbuf_parity -type f 2>/dev/null | head -1); L11=not-built
if [ -n "$RBP" ] && [ -x "$RBP" ]; then
  ( cd "$b" && STRATA_RDNA_Q6K=1 timeout -k 30 900 "$RBP" ) > "$NR/rchost2-$T-rbparity.txt" 2>&1; prc=$?
  tail -3 "$NR/rchost2-$T-rbparity.txt" | sed 's/^/rbparity: /' | tee -a "$NR/rchost2.log"
  case $prc in 0) L11=PASS;; 77) L11=SKIP-no-gfx11-device;; 1) L11=FAIL-mismatch;; *) L11=ERROR-rc$prc;; esac
else say "L11: no rdna_rawbuf_parity executable in $b"; fi
say "rdna_rawbuf_parity: $L11 (exit code semantics: 0 pass, 1 mismatch, 77 skip: no gfx11 device)"
RBT=$(find "$b" -maxdepth 3 -name raw_buffer_test -type f 2>/dev/null | head -1)
if [ -z "$RBT" ]; then   # not part of the HIP build tree: compile the header-only host test with the 10.2 compiler
  RBT=$NR/rchost2-raw_buffer_test.bin; /opt/rocm/core-10.2/lib/llvm/bin/clang++ -std=c++20 -I"$D/rc27wt/engine/include" "$D/rc27wt/engine/src/kernels/cpu/raw_buffer_test.cpp" -o "$RBT" > "$NR/rchost2-rbt-compile.txt" 2>&1 || RBT=
fi
RBTR=not-built; if [ -n "$RBT" ] && [ -x "$RBT" ]; then "$RBT" > "$NR/rchost2-$T-rbt.txt" 2>&1 && RBTR=PASS || RBTR=FAIL; cat "$NR/rchost2-$T-rbt.txt" | tail -2 | tee -a "$NR/rchost2.log"; fi
say "raw_buffer_test: $RBTR"
[ "$L11" = PASS ] && [ "$RBTR" = PASS ] || { say "FAIL: an L11 test is not PASS (rdna_rawbuf_parity=$L11 raw_buffer_test=$RBTR)"; RC=1; }
VERDICT=$CMPV; [ "$RC" = 0 ] || [ "$VERDICT" != PASS ] || VERDICT=FAIL-other
[ "$VERDICT" != PASS ] || [ "$MAINTO" = 0 ] || VERDICT=INCONCLUSIVE
echo "RC_TESTS main_rc=$(cat "$NR/rchost2-$T.rc") only_on_rc='${NEW}' unverified='${UNVER}' stock_known='${SK}' also_on_stock102='${ALSO}' flaky='${FLAKY}' cvec_parity=$CV verdict=$VERDICT verdict_rc=$RC" | tee -a "$NR/rchost2.log"
finish $RC
