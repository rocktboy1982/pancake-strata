#!/bin/sh
# q36pf_make.sh (stage q36pfmake): builds branch tx-q36prefill (head EXPECT_HEAD = 27e4cd056... ) on the box against ROCm /opt/rocm/core-10.0 into its OWN build dir $D/build-q36pf.  NOT RUN.
# Source: $D/q36pf/q36pf.bundle = THIN git bundle (95e0e514d..tx-q36prefill: the box's $D/wt already holds devhead4 = 95e0e514d); fetched into $D/wt as refs/heads/q36pfhead, worktree $D/q36pfwt (detached).
# NEVER touches build-p24 / build-q20 / build-d24* / p24wt / any queue.  Same cmake options as q20r2make.sh (build4.sh recipe, gfx1100, ROCm 10.0, Release, tests ON).
# Targets, one per call: strata, then host tests q36_prompt_route_test q36_requant_test q36_hybrid_fit_test (rc 0 = pass).  Proof string: STRATA_Q36_PF_GROUPED must be in the binary.
# ESTIMATE (NOT measured): 20-45 min for the engine target (a full engine build, as q20r2make / hl102make), 1-3 min for the tests.  Stage quiet_min 30.
# Output: $D/results/q36pfmake.txt, q36pfmake.rc (0 = usable).  Last line: Q36PFMAKE_DONE rc=N.   Env: JOBS (8), EXPECT_HEAD.
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/q36pfmake.txt
B=$D/build-q36pf
WT=$D/q36pfwt
BUNDLE=$D/q36pf/q36pf.bundle
EXPECT_HEAD=${EXPECT_HEAD:-27e4cd056231d0ce47b33613790a9ae0630626b8}
JOBS=${JOBS:-8}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
RK=/opt/rocm/core-10.0
fail() { echo "ERROR q36pfmake: $2" | tee -a "$OUT"; echo "$1" > "$R/q36pfmake.rc"; echo "Q36PFMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "q36pfmake $(date '+%F %T')" | tee -a "$OUT"
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe: read it first"
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify (the prerequisite commit 95e0e514d must be in $D/wt)"
git -C "$D/wt" fetch -q -f "$BUNDLE" tx-q36prefill:refs/heads/q36pfhead >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/q36pfhead)
echo "q36pfhead = $HEAD_NOW" | tee -a "$OUT"
case "$HEAD_NOW" in "$EXPECT_HEAD"*) ;; *) fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD";; esac
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" q36pfhead >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach q36pfhead >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/q36pfmake-head.txt" | tee -a "$OUT"
grep -q "STRATA_Q36_PF_GROUPED" "$WT/engine/src/qwen35/q36_engine.cu" && [ -f "$WT/engine/include/strata/kernels/q36_prompt_route.hpp" ] || fail 5 "the PF_GROUPED switch is not in the checked-out tree: wrong bundle?"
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
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-q36pf=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the arms would not be comparable to tfa-ornq4 / tfa-q36q4";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() {
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/q36pfmake-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "engine build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""
for t in q36_prompt_route_test q36_requant_test q36_hybrid_fit_test; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  timeout -k 10 300 "$exe" > "$R/q36pfmake-$t.txt" 2>&1; r=$?
  echo "TEST $t rc=$r: $(tail -1 "$R/q36pfmake-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac
done
echo "USABLE: engine=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) tests_pass=[${TESTS_OK# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "the engine did not build (see $B/build-strata.log)"
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/q36pfmake-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/q36pfmake-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0 (the screens run through p24wt's harness, ROCm 10.0)"
sha256sum "$B/strata" | tee "$R/q36pfmake-engine.sha256" | tee -a "$OUT"
for s in "STRATA_Q36_PF_GROUPED" "STRATA_Q36_REQUANT_DOWN"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s (the arm of that switch would be inert)" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed: read the lines above (failed tests: [${TESTS_BAD# }])"
echo 0 > "$R/q36pfmake.rc"
echo "Q36PFMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
