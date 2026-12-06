#!/bin/sh
# dmmake.sh (stage dmmake): builds branch dm-policy (origin/dev 48e50a926 + the per-request ECAP key STRATA_REQUEST_ECAP + serve/request_policy.py; every new switch default OFF)
# on the box against ROCm /opt/rocm/core-10.0 into its OWN build dir $D/build-dm.  NOT RUN (PC session 2026-12-03).  Written for specs 1400 .. 1403 whose arms' "exe" is $D/build-dm/strata.
# NEVER touches build-p24, build-d24*, build-mrg, build-hb-*, build-q20, p24wt, d24wt, mrgwt, q20wt, any queue.  Own state: worktree $D/dmwt (detached; ALSO the harness tree of the dm
# stages: the policy lives in terminal/serve/ and the server is started from the tree the harness runs in), ref refs/heads/dmphead in $D/wt (fetched from the bundle), build dir $D/build-dm, results/dmmake*.
#   1. refuse (rc 3) below 30 GiB free disk or when an engine / test / tuner / build / profiler runs
#   2. source: $D/dm/dm-policy.bundle (AUDIT3: THIN bundle b9cd0f074..dm-policy; $D/wt holds b9cd0f074) is verified, fetched as refs/heads/dmphead, worktree $D/dmwt checked out detached; head must be EXPECT_HEAD (rc 5)
#   3. configure with the build4.sh recipe (ROCm 10.0, HIP gfx1100, Release, tests ON), ONE TARGET per call: strata, then the host test verify_ecap_test; every target's rc goes to results/dmmake-<target>.rc
#   4. purity gate (ldd: core-10.0 only), host test run (rc 0 pass, 77 skip), proof strings in the binary, then the policy's python tests (reported only)
# ESTIMATE (NOT measured): strata 20-45 min (full engine build as hl102make / d24make / q20r2make) + the test target 1-2 min.  Quiet 30.  Disk (ESTIMATE): ~1.7 GB build + ~0.4 GB worktree.
# Output: $D/results/dmmake.txt, dmmake.rc (0 = usable).  Last line: DMMAKE_DONE rc=N.   Env: JOBS (8), EXPECT_HEAD.
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/dmmake.txt
B=$D/build-dm
WT=$D/dmwt
BUNDLE=${DM_BUNDLE:-$D/dm/dm-policy-thin.bundle}   # AUDIT3: THIN bundle b9cd0f074..dm-policy (126 KB; b9cd0f074 = hbatwt head, present in $D/wt); the old 170 MB full bundle would also work via DM_BUNDLE=$D/dm/dm-policy.bundle but unpacks ~0.5+ GB of dev history into $D/wt (nvme has 36 GB)
EXPECT_HEAD=${EXPECT_HEAD:-0b30ede834ee1ec9987fd21ca1cea04d40375fda}
JOBS=${JOBS:-8}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
RK=/opt/rocm/core-10.0
fail() { echo "ERROR dmmake: $2" | tee -a "$OUT"; echo "$1" > "$R/dmmake.rc"; echo "DMMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "dmmake $(date '+%F %T')" | tee -a "$OUT"
# 1. refusals
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a new build dir needs ~2-3 GB; the floor is 30)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE (the PC writes it to scratchpad dualmode/box/dm-policy.bundle; the coordinator copies it to $D/dm/)"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt (the one p24make / d24make use)"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh (the recipe whose cmake options this script repeats)"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe this script was written against: read it first"
# 2. source
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify"
git -C "$D/wt" fetch -q -f "$BUNDLE" dm-policy:refs/heads/dmphead >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/dmphead)
echo "dmphead = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD (set EXPECT_HEAD if the bundle was rebuilt on purpose)"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" dmphead >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach dmphead >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/dmmake-head.txt" | tee -a "$OUT"
for x in engine/src/core/verify_ecap_test.cpp terminal/serve/request_policy.py terminal/serve/request_mode.py terminal/serve/test_request_policy.py; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
grep -q "ecap_request_set" "$WT/engine/src/core/verify.cpp" && grep -q "STRATA_REQUEST_ECAP" "$WT/engine/src/program/generate.cpp" || fail 5 "the per-request ECAP key is not in the sources of $WT"
# 3. configure (build4.sh recipe, tests ON) + one target per call
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
ln -sfn "$B" "$WT/build-hip"
mkdir -p "$B"
echo "== configure $B $(date +%T)" | tee -a "$OUT"
"$CM" -S "$WT/engine" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$RK/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$RK > "$B/configure.log" 2>&1 || { tail -20 "$B/configure.log" | tee -a "$OUT"; fail 6 "configure failed (see $B/configure.log)"; }
cv() { grep -m1 "^$2:" "$1/CMakeCache.txt" 2>/dev/null | sed 's/^[^=]*=//'; }
if [ -f "$D/build-p24/CMakeCache.txt" ]; then
  for k in CMAKE_BUILD_TYPE CMAKE_HIP_ARCHITECTURES STRATA_AMD_COMMUNITY_TUNING STRATA_NATIVE_EXPERTS STRATA_WINDOW_MAX_T STRATA_ENABLE_HIP STRATA_ENABLE_CUDA CMAKE_HIP_COMPILER; do
    a=$(cv "$B" "$k"); b=$(cv "$D/build-p24" "$k")
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-dm=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the dm arms would not be comparable";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() { # build_target TARGET -> rc in results/dmmake-TARGET.rc
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/dmmake-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "strata build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""
for t in verify_ecap_test; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; echo NA > "$R/dmmake-$t.rc"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  timeout -k 10 900 "$exe" > "$R/dmmake-$t.txt" 2>&1; r=$?
  echo "TEST $t rc=$r: $(tail -1 "$R/dmmake-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac
done
echo "USABLE: strata=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) tests_pass=[${TESTS_OK# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "strata did not build (see $B/build-strata.log and the lines above); no other check can run on a missing binary"
# 4. purity gate
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/dmmake-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/dmmake-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
echo "$LDD" | grep -q "core-10\.0" || echo "WARNING: no library resolved to core-10.0 in ldd (static link or other path?): read $R/dmmake-ldd.txt" | tee -a "$OUT"
sha256sum "$B/strata" | tee "$R/dmmake-strata.sha256" | tee -a "$OUT"
ls -l --time-style=+%F_%T "$B/strata" | cut -c1-140 | tee -a "$OUT"
timeout -k 10 60 "$B/strata" --version 2>&1 | head -3 | tee -a "$OUT"
# 6. proof strings
for s in "STRATA_REQUEST_ECAP=1 (LOSSY per request" "per-request ecap=%d (-1 off)" "ecapreq"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed (strata is usable only if the USABLE line says ok; failed tests: [${TESTS_BAD# }]; a missing proof string means the arm of that switch would be inert): read the lines above"
# 5. the policy's python tests (reported only)
if [ -x "${ABTEST_PYTHON:-}" ] || ABTEST_PYTHON=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; then
  ( cd "$WT/terminal" && PYTHONDONTWRITEBYTECODE=1 timeout -k 10 600 "$ABTEST_PYTHON" -B -m pytest -q serve/test_request_policy.py serve/test_request_mode.py > "$R/dmmake-pytest.txt" 2>&1 ); echo "pytest policy tests rc=$? (reported only): $(tail -1 "$R/dmmake-pytest.txt" | cut -c1-160)" | tee -a "$OUT"
fi
echo 0 > "$R/dmmake.rc"
echo "DMMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
