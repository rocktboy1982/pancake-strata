#!/bin/sh
# nb102 PATCH (OPTIONAL stage nbtest-102, only with to102.py --with-test102): the host tests of the 10.2 trees (default TAGs up27-102 pos27-102; dev27-102 may be added), stage / rc name nbtest-102, stock = up27-102.
#   WARNING (measured on the 10.0 trees 2026-12-05): ctest -j2 hit the 3300 s cap on BOTH trees (rc 124; 6 resp. 3 failing tests), i.e. about 1 h 50 min for two trees: this stage is NOT in the default queue.
# nb_tests.sh [TAG...]   (stage nbtest; default TAGs: up27 pos27 dev27)   PC-written 2026-12-05, NOT RUN on the box.
# The HOST TESTS (ctest, -j2, 3300 s cap per tree) of every built tree, inside this script file (no ctest on a stage line), then compare with the STOCK tree (build-up27).
# ctest runs in $D/build-TAG with the ROCm environment of that build (10.0: the env file env-TAG.sh in a subshell; -102: the core-10.2 exports).
# PASS rule (as the p27 package): every test failing on pos27 / dev27 also fails on stock (known stock failures are not ours); a test failing ONLY on ours = FAIL (rc 1).
# Results: results/nb/nbtest-TAG.{txt,rc,failed}, results/nbtest.log-less summary lines in results/nb/nbtest.log, results/nbtest.rc.  ESTIMATE (not measured): 10-25 min per tree (p27 package figure).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
STAGE=nbtest-102; RCNAME=nbtest-102
TAGS="$*"; [ -n "$TAGS" ] || TAGS="up27-102 pos27-102"
for t in $TAGS; do case "$t" in up27-102|pos27-102|dev27-102) ;; *) echo "nb_tests.sh (nb102): only 10.2 tags (up27-102 pos27-102 dev27-102), not $t"; exit 2;; esac; done
#  # dev27 added when dev-v0227 exists (owner 2026-12-05)
CT=${NB_CTEST:-/home/linuxbrew/.linuxbrew/bin/ctest}
busy && { say "ERROR box busy"; finish 3; }
need_floor "$D"
for t in $TAGS; do
  [ "$(cat "$R/nbmake-$t.rc" 2>/dev/null)" = 0 ] || { say "ERROR nbmake-$t is not rc 0: no tests"; finish 2; }
done
for t in $TAGS; do
  b=$D/build-$t
  case "$t" in
    *-102) ( export PATH=/opt/rocm/core-10.2/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ROCM_PATH=/opt/rocm/core-10.2 HIP_VISIBLE_DEVICES=0; cd "$b" && timeout -k 60 3300 "$CT" -j2 --output-on-failure ) > "$NR/nbtest-$t.txt" 2>&1; echo $? > "$NR/nbtest-$t.rc";;
    *)     echo 2 > "$NR/nbtest-$t.rc";;   # nb102: unreachable (10.2 tags only)
  esac
  grep -a -E "tests passed|tests failed" "$NR/nbtest-$t.txt" | sed "s/^/$t: /" | tee -a "$NR/nbtest.log"
  grep -a -E "Test +#[0-9]+: .*(Failed|Exception|Timeout)|\(Failed\)|\(Timeout\)" "$NR/nbtest-$t.txt" | sed -E 's/.*Test +#[0-9]+: ([^ ]+).*/\1/' | sort -u > "$NR/nbtest-$t.failed"
  say "$t: ctest rc=$(cat "$NR/nbtest-$t.rc") failed tests: $(wc -l < "$NR/nbtest-$t.failed" | tr -d ' ')"
done
RC=0
if [ -f "$NR/nbtest-up27-102.failed" ]; then
  for t in $TAGS; do [ "$t" = up27-102 ] && continue
    NEW=$(comm -13 "$NR/nbtest-up27-102.failed" "$NR/nbtest-$t.failed" | tr '\n' ' ')
    [ -z "$NEW" ] || { say "FAIL $t: tests failing only on ours (not on stock): $NEW"; RC=1; }
  done
else
  say "WARN no stock result (up27-102 not in the list): cannot separate known failures; every failure counts"
  for t in $TAGS; do [ -s "$NR/nbtest-$t.failed" ] && RC=1; done
fi
say "NB_TESTS_DONE rc=$RC (trees: $TAGS)"
finish $RC
