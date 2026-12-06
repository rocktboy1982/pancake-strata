#!/bin/sh
# trn_make.sh (stage trnmake): builds branch tx-tailrenorm (origin/dm-policy 0b30ede83 + ONE commit: STRATA_ROUTE_TAIL_RENORM gate header, startup line, exit counter, host test; no kernel / device file touched; every new switch default OFF)
# on the box against ROCm /opt/rocm/core-10.0 into its OWN build dir $D/build-trn.  NOT RUN (PC session 2026-12-04).  Written for spec 1600 and trn-gate-spec.json whose arms' "exe" is $D/build-trn/strata.
# NEVER touches build-p24, build-d24*, build-mrg, build-dm, build-hb-*, build-q20, p24wt, d24wt, mrgwt, q20wt, dmwt, any queue.  Own state: worktree $D/trnwt (detached; ALSO the harness tree of the trn
# stages: server and gate tools run from it), ref refs/heads/trnhead in $D/wt (fetched from the bundle), build dir $D/build-trn, results/trnmake*.
#   1. refuse (rc 3) below 30 GiB free disk or when an engine / test / tuner / build / profiler runs
#   2. source: $D/trn/trn-thin.bundle (THIN bundle 0b30ede83..tx-tailrenorm; $D/wt holds 0b30ede83, checked read-only 2026-12-04) is verified, fetched as refs/heads/trnhead, worktree $D/trnwt checked out detached; head must be EXPECT_HEAD (rc 5); the diff against 0b30ede83 must touch only the files of the renorm commit (rc 5)
#   3. configure with the build4.sh recipe (ROCm 10.0, HIP gfx1100, Release, tests ON), ONE TARGET per call: strata, then the host test verify_ecap_test; every target's rc goes to results/trnmake-<target>.rc
#   4. purity gate (ldd: core-10.0 only), host tests run (rc 0 pass, 77 skip), proof strings in the binary
# ESTIMATE (NOT measured): strata 20-45 min (full engine build as hl102make / d24make / q20r2make) + the test target 1-2 min.  Quiet 30.  Disk (ESTIMATE): ~1.7 GB build + ~0.4 GB worktree.
# Output: $D/results/trnmake.txt, trnmake.rc (0 = usable).  Last line: TRNMAKE_DONE rc=N.   Env: JOBS (8), EXPECT_HEAD.
D=${TRN_D:-/home/dan/clone-of-d/pancake-box/leads-test}   # TRN_D / TRN_RK / TRN_CM / TRN_NINJA: stub dry runs only
R=$D/results; mkdir -p "$R"; OUT=$R/trnmake.txt
B=$D/build-trn
WT=$D/trnwt
BUNDLE=${TRN_BUNDLE:-$D/trn/trn-thin.bundle}   # THIN bundle 0b30ede83..tx-tailrenorm (a few KB; 0b30ede83 = the head of the dm-policy build, present in $D/wt: git cat-file -t answered commit on 2026-12-04)
EXPECT_HEAD=${EXPECT_HEAD:-66e1dc1b69337feb4e2b1c3d6734305440bdeb0c}
BASE=0b30ede834ee1ec9987fd21ca1cea04d40375fda
JOBS=${JOBS:-8}
CM=${TRN_CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${TRN_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}
RK=${TRN_RK:-/opt/rocm/core-10.0}
fail() { echo "ERROR trnmake: $2" | tee -a "$OUT"; echo "$1" > "$R/trnmake.rc"; echo "TRNMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "trnmake $(date '+%F %T')" | tee -a "$OUT"
# 1. refusals
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a new build dir needs ~2-3 GB; the floor is 30)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE (the PC writes it to scratchpad tailrenorm/box/trn-thin.bundle; the coordinator copies it to $D/trn/)"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt (the one p24make / d24make use)"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh (the recipe whose cmake options this script repeats)"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe this script was written against: read it first"
# 2. source
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify"
git -C "$D/wt" fetch -q -f "$BUNDLE" tx-tailrenorm:refs/heads/trnhead >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/trnhead)
echo "trnhead = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD (set EXPECT_HEAD if the bundle was rebuilt on purpose)"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" trnhead >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach trnhead >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/trnmake-head.txt" | tee -a "$OUT"
for x in engine/src/core/verify_ecap_test.cpp engine/src/core/tail_renorm_test.cpp engine/include/strata/core/tail_renorm.hpp engine/src/core/device_hits_plan_test.cpp; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
grep -q "route_tail_renorm(" "$WT/engine/src/core/verify.cpp" && grep -q "tail_renorm_startup_text" "$WT/engine/src/program/generate.cpp" || fail 5 "the renorm commit is not in the sources of $WT"
# audit: this build differs from the dm-policy build by the renorm commit ONLY: no kernel / device file, nothing else
ALLOWED="engine/cmake/backends/cpu.cmake engine/include/strata/core/expert_source.hpp engine/include/strata/core/tail_renorm.hpp engine/src/core/conversation_disk_env.def engine/src/core/expert_source.cpp engine/src/core/tail_renorm_test.cpp engine/src/core/verify.cpp engine/src/program/generate.cpp terminal/data/settings-register.json"
for f in $(git -C "$WT" diff --name-only "$BASE" HEAD); do
  case " $ALLOWED " in *" $f "*) echo "diff vs dm-policy build: $f (expected)" | tee -a "$OUT";; *) fail 5 "unexpected changed file vs $BASE: $f";; esac
done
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
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-trn=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the dm arms would not be comparable";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() { # build_target TARGET -> rc in results/trnmake-TARGET.rc
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/trnmake-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "strata build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""
for t in tail_renorm_test device_hits_plan_test verify_ecap_test; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; echo NA > "$R/trnmake-$t.rc"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  timeout -k 10 900 "$exe" > "$R/trnmake-$t.txt" 2>&1; r=$?
  echo "TEST $t rc=$r: $(tail -1 "$R/trnmake-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac
done
echo "USABLE: strata=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) tests_pass=[${TESTS_OK# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "strata did not build (see $B/build-strata.log and the lines above); no other check can run on a missing binary"
# 4. purity gate
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/trnmake-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/trnmake-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
echo "$LDD" | grep -q "core-10\.0" || echo "WARNING: no library resolved to core-10.0 in ldd (static link or other path?): read $R/trnmake-ldd.txt" | tee -a "$OUT"
sha256sum "$B/strata" | tee "$R/trnmake-strata.sha256" | tee -a "$OUT"
ls -l --time-style=+%F_%T "$B/strata" | cut -c1-140 | tee -a "$OUT"
timeout -k 10 60 "$B/strata" --version 2>&1 | head -3 | tee -a "$OUT"
# 6. proof strings
for s in "STRATA_ROUTE_TAIL_RENORM=1 is ON (LOSSY)" "route tail renorm: %lld token rows" "STRATA_ROUTE_TAIL_SKIP=%d is ON" "STRATA_REQUEST_ECAP=1 (LOSSY per request"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed (strata is usable only if the USABLE line says ok; failed tests: [${TESTS_BAD# }]; a missing proof string means the arm of that switch would be inert): read the lines above"
echo 0 > "$R/trnmake.rc"
echo "TRNMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
