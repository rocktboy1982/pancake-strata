#!/bin/sh
# rc_tests.sh   (stage rchost)   PC-written 2026-12-06, adapted 2026-12-07 (nb102 common; pos27 list), NOT RUN on the box.
# Host tests (ctest) of the release candidate build-rc27-102 (ROCm 10.2, owner rule 'tests only on 10.2'), compared with the STOCK failures already measured on the box.
# Differences to nb_tests.sh: (1) only the rc tree is run (the stock tree result of 2026-12-05 is reused: results/nb/nbtest-up27.failed, MEASURED then: 393/394 done, cvec_parity hung);
# (2) cvec_parity is EXCLUDED from the main run (ctest -E) and run alone with a 900 s cap, because on both trees of 2026-12-05 it consumed the whole 3300 s stage limit (110 min for two trees);
#     it is reported as HUNG-LIKE-STOCK when it times out here too (unverified pair, T-2149), never as a pass;
# (3) PASS rule unchanged: every test failing on rc must also fail on stock (nbtest-up27.failed, ROCm 10.0 then; if results/nb/nbtest-up27-102.failed exists it is used too); a test failing ONLY on rc = FAIL.
# ESTIMATE (not measured): main run ~10-25 min (the 2026-12-05 run reached 393 of 394 tests inside the 3300 s cap), cvec_parity 15 min cap: ~25-40 min instead of 55.
# Results: results/nb/rchost-rc27-102.{txt,rc,failed}, results/rchost.rc.
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=rchost; RCNAME=rchost
T=rc27-102; b=$D/build-$T
CT=${NB_CTEST:-/home/linuxbrew/.linuxbrew/bin/ctest}
[ "$(cat "$R/nbmake-$T.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-$T is not rc 0"; finish 2; }
[ -f "$NR/nbtest-up27.failed" ] || { say "ERROR no stock result $NR/nbtest-up27.failed (the 2026-12-05 nbtest): without it no failure can be separated from stock"; finish 2; }
busy && { say "ERROR box busy"; finish 3; }
need_floor "$D"
export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0
( cd "$b" && timeout -k 60 3300 "$CT" -j2 --output-on-failure -E cvec_parity ) > "$NR/rchost-$T.txt" 2>&1; echo $? > "$NR/rchost-$T.rc"
grep -a -E "tests passed|tests failed" "$NR/rchost-$T.txt" | sed "s/^/$T: /" | tee -a "$NR/rchost.log"
grep -a -E "Test +#[0-9]+: .*(Failed|Exception|Timeout)|\(Failed\)|\(Timeout\)" "$NR/rchost-$T.txt" | sed -E 's/.*Test +#[0-9]+: ([^ ]+).*/\1/' | sort -u > "$NR/rchost-$T.failed"
say "$T: main ctest rc=$(cat "$NR/rchost-$T.rc") failed: $(wc -l < "$NR/rchost-$T.failed" | tr -d ' ')"
CV=not-run
( cd "$b" && timeout -k 30 900 "$CT" --output-on-failure -R '^cvec_parity$' ) > "$NR/rchost-$T-cvec.txt" 2>&1; cvrc=$?
case $cvrc in 0) CV=PASS;; 124|137) CV=TIMEOUT-900s;; *) CV=FAIL-rc$cvrc;; esac
say "cvec_parity alone: $CV (stock: timed out on 2026-12-05, T-2149: a TIMEOUT here is the same behaviour, unresolved, NOT a pass)"
RC=0
[ -f "$NR/nbtest-pos27.failed" ] && say "info: the positives-v0227 10.0 host test failed (all also on stock): $(tr '
' ' ' < "$NR/nbtest-pos27.failed")"
NEW=$(comm -13 "$NR/nbtest-up27.failed" "$NR/rchost-$T.failed" | tr '\n' ' ')
if [ -f "$NR/nbtest-up27-102.failed" ]; then NEW=$(comm -13 "$NR/nbtest-up27-102.failed" "$NR/rchost-$T.failed" | tr '\n' ' '); say "(stock list used: ROCm 10.2 file)"; fi
[ -z "$NEW" ] || { say "FAIL: tests failing only on the rc (not on stock): $NEW"; RC=1; }
case "$CV" in FAIL-*) say "FAIL: cvec_parity failed fast (stock hung): read $NR/rchost-$T-cvec.txt"; RC=1;; esac
echo "RC_TESTS main_rc=$(cat "$NR/rchost-$T.rc") only_on_rc='${NEW}' cvec_parity=$CV verdict_rc=$RC" | tee -a "$NR/rchost.log"
finish $RC
