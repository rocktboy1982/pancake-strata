#!/bin/sh
# q20r2make.sh (stage q20r2make): builds branch q20-r2 (origin/q20-r2 5e1541b0d = dev ac622bd0e + q20-audit 38dc5b0f0 (STRATA_RDNA_Q3K Q3_K wave32 GEMV, Q2_0 host tests, profile skeleton)
# + q20-r2 (STRATA_VERIFY_ECAP_WBUDGET, q20_hybrid_plan.py); every new switch default OFF) on the box against ROCm /opt/rocm/core-10.0 into its OWN build dir $D/build-q20.
# NOT RUN (PC session 2026-12-03).  Written for the Q2_0 specs 1302 (kernels) and 1303 (ECAP / WBUDGET), whose arms' "exe" point at $D/build-q20/strata.
# NEVER touches build-p24 (the Inkling stages inkport1make / inkfusemake / inkcapmake / inkr2make / inkallmake rebuild it from other branches), build-d24*, build-mrg, build-hb-*, p24wt, d24wt, mrgwt, any queue.
# Own state: worktree $D/q20wt (detached), ref refs/heads/q20r2head in $D/wt (fetched from the bundle), build dir $D/build-q20, results/q20r2make*.
#   1. refuse (rc 3) when free disk on the box volume < 30 GiB, or when an engine / test / tuner / build / profiler runs
#   2. source: $D/q20build/q20-r2.bundle (FULL bundle, branch q20-r2) is verified, fetched into $D/wt as refs/heads/q20r2head, worktree $D/q20wt is checked out detached at it;
#      the head must be the expected commit EXPECT_HEAD (rc 5 otherwise); the files of both code commits must be in the tree
#   3. configure with the build4.sh recipe (ROCm 10.0, HIP gfx1100, Release, tests ON; same cmake options as build-p24 / build-d24) and ONE TARGET per call (hlallmake lesson: a failed
#      target must not hide the others): strata, then the host tests verify_ecap_test, q2_fast_parity_test, q2_0_scalar_ref_test, rdna_q3k_decode_test.  Every target's rc goes to
#      results/q20r2make-<target>.rc (0 = built); the script prints "USABLE: strata=.. tests=.." at the end.  The configure options are compared with build-p24's CMakeCache (log only,
#      fatal only for the option that decides the kernels/arch)
#   4. purity gate: ldd of the binary must resolve ROCm libraries to core-10.0 only (never core-10.2: the Q2_0 specs run through p24wt's harness, which hardcodes core-10.0)
#   5. host tests run directly on the box CPU: rc 0 = pass, rc 77 = SKIP (reported, not a failure), anything else = FAIL (overall rc 1).  A test target that does not exist in the tree
#      (rdna_q3k_decode_test lives under STRATA_BUILD_TESTS in quant.cmake) is reported UNAVAILABLE, not a failure.
#   6. proof strings must be in the binary (grep -a): STRATA_VERIFY_ECAP_WBUDGET (the startup line text), STRATA_RDNA_Q3K, rdna.mmvq.kq_q3k (the dispatch-report name the q20-q3k arm greps for)
# ESTIMATE (NOT measured): strata 20-45 min (a full engine build as hl102make / d24make; ninja is incremental, so a re-run after a fix is much shorter) + 4 small test targets 1-3 min
#   + tests < 1 min.  Stage quiet_min 30.  Disk: a new build dir ~1.7 GB (owner estimate; label ESTIMATE) + the worktree checkout + the fetched objects + the bundle, see README-q20build.txt.
# Output: $D/results/q20r2make.txt (also the stage stdout), q20r2make.rc (0 = strata usable AND proof strings AND every test that ran passed).  Last line: Q20R2MAKE_DONE rc=N
# Env: JOBS (8).  EXPECT_HEAD (default 5e1541b0d9c44078a98489a93955fc208f221302).
D=/home/dan/clone-of-d/pancake-box/leads-test
R=$D/results; mkdir -p "$R"; OUT=$R/q20r2make.txt
B=$D/build-q20
WT=$D/q20wt
BUNDLE=$D/q20build/q20-r2.bundle
EXPECT_HEAD=${EXPECT_HEAD:-5e1541b0d9c44078a98489a93955fc208f221302}
JOBS=${JOBS:-8}
CM=/home/linuxbrew/.linuxbrew/bin/cmake
NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
RK=/opt/rocm/core-10.0
fail() { echo "ERROR q20r2make: $2" | tee -a "$OUT"; echo "$1" > "$R/q20r2make.rc"; echo "Q20R2MAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "q20r2make $(date '+%F %T')" | tee -a "$OUT"
# 1. refusals
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a new build dir needs ~2-3 GB; the floor is 30)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE (the PC writes it to scratchpad q20build/q20-r2.bundle; the coordinator copies it to $D/q20build/)"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt (the one p24make / d24make use)"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh (the recipe whose cmake options this script repeats)"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe this script was written against: read it first"
# 2. source
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify"
git -C "$D/wt" fetch -q -f "$BUNDLE" q20-r2:refs/heads/q20r2head >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/q20r2head)
echo "q20r2head = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD (set EXPECT_HEAD if the bundle was rebuilt on purpose)"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" q20r2head >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach q20r2head >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/q20r2make-head.txt" | tee -a "$OUT"
for x in engine/include/strata/kernels/rdna_q3k_decode.hpp engine/src/core/verify_ecap_test.cpp engine/tests/core/q2_0_scalar_ref_test.cpp tools/pancake/q20_hybrid_plan.py terminal/tools/gguf_writer.py; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
grep -q "STRATA_VERIFY_ECAP_WBUDGET" "$WT/engine/src/core/verify.cpp" && grep -q "STRATA_RDNA_Q3K" "$WT/engine/src/kernels/cuda/rdna_mmvq.cu" || fail 5 "the q20-r2 / q20-audit switches are not in the sources of $WT"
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
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-q20=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the Q2_0 arms would not be comparable";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() { # build_target TARGET -> rc in results/q20r2make-TARGET.rc
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/q20r2make-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "strata build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""
for t in verify_ecap_test q2_fast_parity_test q2_0_scalar_ref_test rdna_q3k_decode_test; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; echo NA > "$R/q20r2make-$t.rc"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  timeout -k 10 900 "$exe" > "$R/q20r2make-$t.txt" 2>&1; r=$?
  echo "TEST $t rc=$r: $(tail -1 "$R/q20r2make-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac
done
echo "USABLE: strata=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) tests_pass=[${TESTS_OK# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "strata did not build (see $B/build-strata.log and the lines above); no other check can run on a missing binary"
# 4. purity gate
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/q20r2make-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/q20r2make-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
echo "$LDD" | grep -q "core-10\.0" || echo "WARNING: no library resolved to core-10.0 in ldd (static link or other path?): read $R/q20r2make-ldd.txt" | tee -a "$OUT"
sha256sum "$B/strata" | tee "$R/q20r2make-strata.sha256" | tee -a "$OUT"
ls -l --time-style=+%F_%T "$B/strata" | cut -c1-140 | tee -a "$OUT"
timeout -k 10 60 "$B/strata" --version 2>&1 | head -3 | tee -a "$OUT"
# 6. proof strings
for s in "STRATA_VERIFY_ECAP_WBUDGET=%g (LOSSY" "STRATA_RDNA_Q3K" "rdna.mmvq.kq_q3k"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed (strata is usable only if the USABLE line says ok; failed tests: [${TESTS_BAD# }]; a missing proof string means the arm of that switch would be inert): read the lines above"
echo 0 > "$R/q20r2make.rc"
echo "Q20R2MAKE_DONE rc=0" | tee -a "$OUT"; exit 0
