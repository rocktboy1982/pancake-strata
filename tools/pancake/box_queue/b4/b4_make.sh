#!/bin/sh
# b4_make.sh (stage b4make): builds branch tx-b4-telemetry (origin/dev 48e50a926 + ONE commit b7d4dbf75: STRATA_TELEMETRY and STRATA_WINDOW_TRACE_TIMING, exactness class E0 = observe only, both default off; no .cu / .hip file touched)
# on the box against ROCm /opt/rocm/core-10.0 into its OWN build dir $D/build-b4.  NOT RUN (PC session 2026-12-04).  Model: tailrenorm/trn_make.sh (stage trnmake).  Written for spec 1470 / 1471 whose arms' "exe" is $D/build-b4/strata.
# NEVER touches build-p24, build-d24*, build-mrg, build-dm, build-hb-*, build-q20, build-trn, p24wt, d24wt, mrgwt, q20wt, dmwt, trnwt, any queue.  Own state: worktree $D/b4wt (detached; ALSO the harness tree of the b4 stages: the abtest with the
# telemetry attach, telemetry_parse.py and wtrace.py run from it), ref refs/heads/b4head in $D/wt (fetched from the bundle), build dir $D/build-b4, trace dir $D/b4, results/b4make*.
#   1. refuse (rc 3) below 30 GiB free disk or when an engine / test / tuner / build / profiler runs
#   2. source: $D/b4/b4-thin.bundle (THIN bundle 48e50a926..tx-b4-telemetry; $D/wt holds 48e50a926 and d21e2af11: git cat-file -t answered commit, read-only ssh 2026-12-04) is verified, fetched as refs/heads/b4head,
#      worktree $D/b4wt checked out detached; head must be EXPECT_HEAD (rc 5); the diff against 48e50a926 must touch only the files of the B4 commit and no .cu / .hip / .cuh file (rc 5)
#   3. configure with the build4.sh recipe (ROCm 10.0, HIP gfx1100, Release, tests ON), ONE TARGET per call: strata, then the host tests telemetry_test and window_trace_test; every target's rc goes to results/b4make-<target>.rc
#   4. host python tests (informational for the server test; the parser test is a must when pytest and numpy exist), purity gate (ldd: core-10.0 only), proof strings in the binary
# ESTIMATE (NOT measured): strata 20-45 min (full engine build as hl102make / d24make / q20r2make / trnmake) + the two test targets 1-3 min.  Quiet 30.  Disk (ESTIMATE): ~1.7 GB build + ~0.4 GB worktree.
# Output: $D/results/b4make.txt, b4make.rc (0 = usable).  Last line: B4MAKE_DONE rc=N.   Env: JOBS (8), EXPECT_HEAD, B4_PY (python for the host python tests).
D=${B4_D:-/home/dan/clone-of-d/pancake-box/leads-test}   # B4_D / B4_RK / B4_CM / B4_NINJA: stub dry runs only
R=$D/results; mkdir -p "$R"; OUT=$R/b4make.txt
B=$D/build-b4
WT=$D/b4wt
BUNDLE=${B4_BUNDLE:-$D/b4/b4-thin.bundle}   # THIN bundle 48e50a926..tx-b4-telemetry (33 KB)
EXPECT_HEAD=${EXPECT_HEAD:-b7d4dbf75d8d8e5227289db6b09f3c89bfa3cff4}
BASE=48e50a92631cd94daa9e47375acb5e6924cf452c
JOBS=${JOBS:-8}
CM=${B4_CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${B4_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}
RK=${B4_RK:-/opt/rocm/core-10.0}
PYX=${B4_PY:-/home/dan/clone-of-d/src/Strata-win/.venv/bin/python}
NICEC=${B4_NICE-nice -n 10}   # B4_NICE= (empty) runs the builds un-niced: stub dry runs only
fail() { echo "ERROR b4make: $2" | tee -a "$OUT"; echo "$1" > "$R/b4make.rc"; echo "B4MAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "b4make $(date '+%F %T')" | tee -a "$OUT"
# 1. refusals
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a new build dir needs ~2-3 GB; the floor is 30)"
if [ -z "${B4_NOBUSY:-}" ] && pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE (the PC writes it to scratchpad gdnb4/box/b4/b4-thin.bundle; copy it to $D/b4/)"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt (the one p24make / d24make / trnmake use)"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh (the recipe whose cmake options this script repeats)"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe this script was written against: read it first"
[ "$(git -C "$D/wt" cat-file -t "$BASE" 2>/dev/null)" = commit ] || fail 2 "the prerequisite commit $BASE is not in $D/wt (the thin bundle needs it): choose d21e2af11 as the prerequisite and rebuild the bundle on the PC"
# 2. source
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify"
git -C "$D/wt" fetch -q -f "$BUNDLE" tx-b4-telemetry:refs/heads/b4head >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/b4head)
echo "b4head = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD (set EXPECT_HEAD if the bundle was rebuilt on purpose)"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" b4head >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach b4head >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/b4make-head.txt" | tee -a "$OUT"
for x in engine/include/strata/core/telemetry.hpp engine/src/core/telemetry_test.cpp engine/src/core/window_trace_test.cpp tools/pancake/telemetry_parse.py tools/pancake/trace/wtrace.py tools/pancake/abtest.py; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
grep -q "telemetry().init_from_env" "$WT/engine/src/program/generate.cpp" && grep -q "STRATA_WINDOW_TRACE_TIMING" "$WT/engine/include/strata/core/window_trace.hpp" || fail 5 "the B4 commit is not in the sources of $WT"
# audit: this build differs from origin/dev 48e50a926 by the B4 commit ONLY: nothing under a kernel suffix, nothing else
ALLOWED="bench/results/2026-12-04-b4-telemetry/fragments/B4-telemetry.md docs/SETTINGS.md engine/cmake/backends/cpu.cmake engine/include/strata/core/switch_report.hpp engine/include/strata/core/telemetry.hpp engine/include/strata/core/window_trace.hpp engine/src/core/telemetry_test.cpp engine/src/core/window_trace_test.cpp engine/src/program/generate.cpp terminal/data/settings-register.json terminal/serve/engine_telemetry.py terminal/serve/server.py terminal/serve/status_page.py terminal/serve/test_engine_telemetry.py tools/pancake/abtest.py tools/pancake/switch_report.py tools/pancake/telemetry_parse.py tools/pancake/test_telemetry_parse.py tools/pancake/trace/wtrace.py"
for f in $(git -C "$WT" diff --name-only "$BASE" HEAD); do
  case "$f" in *.cu|*.cuh|*.hip|*.hip.cpp) fail 5 "a kernel file changed vs $BASE: $f (the commit is claimed to touch none)";; esac
  case " $ALLOWED " in *" $f "*) echo "diff vs dev 48e50a926: $f (expected)" | tee -a "$OUT";; *) fail 5 "unexpected changed file vs $BASE: $f";; esac
done
# 3. configure (build4.sh recipe, tests ON) + one target per call
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
ln -sfn "$B" "$WT/build-hip"
mkdir -p "$B" "$D/b4"
echo "== configure $B $(date +%T)" | tee -a "$OUT"
"$CM" -S "$WT/engine" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$RK/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$RK > "$B/configure.log" 2>&1 || { tail -20 "$B/configure.log" | tee -a "$OUT"; fail 6 "configure failed (see $B/configure.log)"; }
cv() { grep -m1 "^$2:" "$1/CMakeCache.txt" 2>/dev/null | sed 's/^[^=]*=//'; }
if [ -f "$D/build-p24/CMakeCache.txt" ]; then
  for k in CMAKE_BUILD_TYPE CMAKE_HIP_ARCHITECTURES STRATA_AMD_COMMUNITY_TUNING STRATA_NATIVE_EXPERTS STRATA_WINDOW_MAX_T STRATA_ENABLE_HIP STRATA_ENABLE_CUDA CMAKE_HIP_COMPILER; do
    a=$(cv "$B" "$k"); b=$(cv "$D/build-p24" "$k")
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-b4=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the arms would not be comparable";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() { # build_target TARGET -> rc in results/b4make-TARGET.rc
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  $NICEC "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/b4make-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "strata build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""
for t in telemetry_test window_trace_test; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; echo NA > "$R/b4make-$t.rc"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  timeout -k 10 900 "$exe" > "$R/b4make-$t.txt" 2>&1; r=$?
  echo "TEST $t rc=$r: $(tail -1 "$R/b4make-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac
done
echo "USABLE: strata=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) tests_pass=[${TESTS_OK# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "strata did not build (see $B/build-strata.log and the lines above); no other check can run on a missing binary"
# 4a. host python tests (the parser test is what the screen's cross-check stands on: a must when pytest + numpy exist; the server test is informational)
[ -x "$PYX" ] || command -v "$PYX" >/dev/null 2>&1 || PYX=python3
export PYTHONDONTWRITEBYTECODE=1
if "$PYX" -c "import pytest, numpy" >/dev/null 2>&1; then
  ( cd "$WT" && "$PYX" -m pytest -q -p no:cacheprovider tools/pancake/test_telemetry_parse.py ) > "$R/b4make-pytest-parse.txt" 2>&1; r=$?
  echo "PYTEST test_telemetry_parse rc=$r: $(tail -1 "$R/b4make-pytest-parse.txt" | cut -c1-160)" | tee -a "$OUT"
  [ $r -eq 0 ] || { BAD=1; echo "FAILED: the parser test (the screen's cross-check would not be trusted)" | tee -a "$OUT"; }
else echo "PYTEST test_telemetry_parse: pytest or numpy missing in $PYX (UNAVAILABLE: run python tools/pancake/telemetry_parse.py on an engine log by hand)" | tee -a "$OUT"; fi
( cd "$WT/terminal" && timeout -k 10 300 "$PYX" -m unittest serve.test_engine_telemetry ) > "$R/b4make-unittest-serve.txt" 2>&1; r=$?
echo "UNITTEST serve.test_engine_telemetry rc=$r (informational): $(tail -1 "$R/b4make-unittest-serve.txt" | cut -c1-160)" | tee -a "$OUT"
# 4b. purity gate
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/b4make-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/b4make-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
echo "$LDD" | grep -q "core-10\.0" || echo "WARNING: no library resolved to core-10.0 in ldd (static link or other path?): read $R/b4make-ldd.txt" | tee -a "$OUT"
sha256sum "$B/strata" | tee "$R/b4make-strata.sha256" | tee -a "$OUT"
ls -l --time-style=+%F_%T "$B/strata" | cut -c1-140 | tee -a "$OUT"
timeout -k 10 60 "$B/strata" --version 2>&1 | head -3 | tee -a "$OUT"
# 5. proof strings (the arms' proof regexes of spec 1470 / 1471 come from exactly these format strings)
for s in "strata telemetry: req=%lld tokens=%lld windows=%lld" "per-request telemetry line (STRATA_TELEMETRY=1, observe only)" "window records carry the host timing (STRATA_WINDOW_TRACE_TIMING)" "strata telemetry: no verify-window routing was recorded" "STRATA_TELEMETRY"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed (strata is usable only if the USABLE line says ok; failed tests: [${TESTS_BAD# }]; a missing proof string means the arm of that switch would be inert): read the lines above"
echo 0 > "$R/b4make.rc"
echo "B4MAKE_DONE rc=0" | tee -a "$OUT"; exit 0
