#!/bin/sh
# kn_make.sh (stage knmake): builds branch tx-k-box (origin/dev 39af64475 + tx-k-r15 + tx-k-r12 + one merge commit; two EXACT kernel switches, default OFF) on the box against ROCm /opt/rocm/core-10.0
# into its OWN build dir $D/build-kn.  NOT RUN (PC session 2026-12-04).  Written for spec 1700 whose arms' "exe" is $D/build-kn/strata.
#   R15: STRATA_NH_TILE=192 / 256  (native_h11p_kernel, the prompt expert kernel: items of 3 / 4 tiles of 64 tokens)       files: moe_fused_iq.cu and its header / test / stub
#   R12: STRATA_RDNA_UNR=1/2/4/8   (rdna_q6k_kernel / rdna_kq_kernel: unroll of the K loop of the dense decode GEMVs)       files: rdna_mmvq.cu and rdna_unr.hpp
# NEVER touches build-p24, build-d24*, build-mrg, build-dm, build-hb-*, build-q20, build-trn, p24wt, d24wt, mrgwt, q20wt, dmwt, trnwt, any queue.  Own state: worktree $D/knwt (detached; ALSO the harness tree of the
# kn stages), ref refs/heads/knhead in $D/wt (fetched from the bundle), build dir $D/build-kn, results/knmake*.
#   1. refuse (rc 3) below 30 GiB free disk or when an engine / test / tuner / build / profiler runs
#   2. source: $D/kn/kn-thin.bundle (THIN bundle 39af64475..tx-k-box) is verified, fetched as refs/heads/knhead, worktree $D/knwt checked out detached; head must be EXPECT_HEAD (rc 5); the diff against 39af64475
#      must touch only the files of the two branches (rc 5).  39af64475 (origin/dev) must be present in $D/wt: if `git bundle verify` says a prerequisite is missing, fetch dev into $D/wt first (UNVERIFIED: the box was
#      not read from this session; the dev builds of 2026-12-02 / 12-03 came from bundles of dev heads, so some dev ancestor is there, not necessarily this one).
#   3. configure with the build4.sh recipe (ROCm 10.0, HIP gfx1100, Release, tests ON), ONE TARGET per call: strata, then the test targets; every target's rc goes to results/knmake-<target>.rc
#   4. purity gate (ldd: core-10.0 only), host tests run (rc 0 pass, 77 skip), proof strings in the binary
# The GPU parity tests (hip_prefill_fused_iq, rdna_unr_parity) are BUILT here and RUN in stage knscreen (they need the card; this stage refuses a busy box).
# ESTIMATE (NOT measured): strata 20-45 min (full engine build as hl102make / d24make / q20r2make; moe_fused_iq.cu now has 22 more native_h11p instances and rdna_mmvq.cu 126 more GEMV instances: a few minutes more
# than the dev build) + 2-4 min for the test targets.  Quiet 30.  Disk (ESTIMATE): ~1.7 GB build + ~0.4 GB worktree.
# Output: $D/results/knmake.txt, knmake.rc (0 = usable).  Last line: KNMAKE_DONE rc=N.   Env: JOBS (8), EXPECT_HEAD.
D=${KN_D:-/home/dan/clone-of-d/pancake-box/leads-test}   # KN_D / KN_RK / KN_CM / KN_NINJA: stub dry runs only
R=$D/results; mkdir -p "$R"; OUT=$R/knmake.txt
B=$D/build-kn
WT=$D/knwt
BUNDLE=${KN_BUNDLE:-$D/kn/kn-thin.bundle}
EXPECT_HEAD=${EXPECT_HEAD:-5e2ee550f91e6e2dceefa331410a6eb1b6bd21af}
BASE=39af644753ad54f140615375ce405e1c278ee44a
JOBS=${JOBS:-8}
CM=${KN_CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${KN_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}
RK=${KN_RK:-/opt/rocm/core-10.0}
fail() { echo "ERROR knmake: $2" | tee -a "$OUT"; echo "$1" > "$R/knmake.rc"; echo "KNMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "knmake $(date '+%F %T')" | tee -a "$OUT"
# 1. refusals
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build (a new build dir needs ~2-3 GB; the floor is 30)"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner / build running): not starting"; fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE (the PC writes it to scratchpad kernels/box/kn-thin.bundle; the coordinator copies it to $D/kn/)"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt (the one p24make / d24make use)"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh (the recipe whose cmake options this script repeats)"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe this script was written against: read it first"
# 2. source
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify (a missing prerequisite 39af64475 = fetch origin/dev into $D/wt first)"
git -C "$D/wt" fetch -q -f "$BUNDLE" tx-k-box:refs/heads/knhead >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/knhead)
echo "knhead = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD (set EXPECT_HEAD if the bundle was rebuilt on purpose)"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" knhead >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach knhead >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/knmake-head.txt" | tee -a "$OUT"
for x in engine/include/strata/prefill/nh_tile.hpp engine/include/strata/kernels/rdna_unr.hpp engine/src/prefill/nh_tile_sim_test.cpp engine/src/kernels/rdna_unr_parity.cpp engine/src/kernels/rdna_unr_pick_test.cpp; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
grep -q "STRATA_NH_TILE" "$WT/engine/src/prefill/moe_fused_iq.cu" && grep -q "STRATA_RDNA_UNR" "$WT/engine/src/kernels/cuda/rdna_mmvq.cu" || fail 5 "the two switches are not in the sources of $WT"
# audit: this build differs from origin/dev by the two branches ONLY (no result file counts: bench/results is data)
ALLOWED="LEADS.md docs/SETTINGS.md engine/cmake/backends/cpu.cmake engine/cmake/backends/hip.cmake engine/cmake/strata_gpu_engine.cmake engine/include/strata/kernels/rdna_unr.hpp engine/include/strata/prefill/moe_fused_iq.hpp engine/include/strata/prefill/nh_tile.hpp engine/src/core/conversation_disk_env.def engine/src/kernels/cuda/rdna_mmvq.cu engine/src/kernels/rdna_unr_parity.cpp engine/src/kernels/rdna_unr_pick_test.cpp engine/src/prefill/moe_fused_iq.cu engine/src/prefill/moe_fused_stub.cpp engine/src/prefill/nh_tile_sim_test.cpp engine/src/prefill/prefill.cpp engine/tests/cuda/prefill_fused_iq_test.cpp terminal/data/settings-register.json"
for f in $(git -C "$WT" diff --name-only "$BASE" HEAD); do
  case "$f" in bench/results/*) continue;; esac
  case " $ALLOWED " in *" $f "*) echo "diff vs origin/dev: $f (expected)" | tee -a "$OUT";; *) fail 5 "unexpected changed file vs $BASE: $f";; esac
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
    if [ "$a" = "$b" ]; then echo "cache $k = $a (same as build-p24)" | tee -a "$OUT"; else echo "cache $k: build-kn=$a build-p24=$b  <-- DIFFERS" | tee -a "$OUT"; case $k in CMAKE_HIP_ARCHITECTURES|STRATA_WINDOW_MAX_T|STRATA_NATIVE_EXPERTS) fail 6 "option $k differs from build-p24: the arms would not be comparable";; esac; fi
  done
else echo "no build-p24/CMakeCache.txt to compare with (skipped)" | tee -a "$OUT"; fi
BAD=0; STRATA_OK=0
build_target() { # build_target TARGET -> rc in results/knmake-TARGET.rc
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/knmake-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
T0=$(date +%s)
build_target strata && [ -x "$B/strata" ] && STRATA_OK=1
echo "strata build: ok=$STRATA_OK duration $(( $(date +%s) - T0 )) s" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || BAD=1
TESTS_OK=""; TESTS_BAD=""; TESTS_NA=""; TESTS_BUILT=""
for t in nh_tile_sim_test rdna_unr_pick_test hip_prefill_fused_iq rdna_unr_parity rdna_mmvq_parity; do
  if ! "$CM" --build "$B" --target help 2>/dev/null | grep -qw "$t"; then echo "TEST $t: target not in this configuration (UNAVAILABLE)" | tee -a "$OUT"; echo NA > "$R/knmake-$t.rc"; TESTS_NA="$TESTS_NA $t"; continue; fi
  build_target "$t" || { BAD=1; TESTS_BAD="$TESTS_BAD $t(build)"; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; TESTS_BAD="$TESTS_BAD $t(nobin)"; continue; }
  case "$t" in
    nh_tile_sim_test|rdna_unr_pick_test)   # host tests: run here
      timeout -k 10 900 "$exe" > "$R/knmake-$t.txt" 2>&1; r=$?
      echo "TEST $t rc=$r: $(tail -1 "$R/knmake-$t.txt" | cut -c1-200)" | tee -a "$OUT"
      case $r in 0) TESTS_OK="$TESTS_OK $t";; 77) TESTS_NA="$TESTS_NA $t(SKIP rc77)";; *) BAD=1; TESTS_BAD="$TESTS_BAD $t(rc=$r)";; esac;;
    *) echo "TEST $t: built ($exe), runs in stage knscreen (GPU)" | tee -a "$OUT"; TESTS_BUILT="$TESTS_BUILT $t";;
  esac
done
echo "USABLE: strata=$([ $STRATA_OK = 1 ] && echo ok || echo FAILED) host_tests_pass=[${TESTS_OK# }] built_for_knscreen=[${TESTS_BUILT# }] tests_fail=[${TESTS_BAD# }] tests_unavailable_or_skipped=[${TESTS_NA# }]" | tee -a "$OUT"
[ $STRATA_OK = 1 ] || fail 7 "strata did not build (see $B/build-strata.log and the lines above); no other check can run on a missing binary"
# 4. purity gate
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -E "rocm|hip|amdhip|hsa|roc" | sed 's/^[ \t]*//' | tee "$R/knmake-ldd.txt" | tee -a "$OUT"
echo "$LDD" | grep -q "not found" && fail 7 "ldd: a library is not found (see $R/knmake-ldd.txt)"
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
echo "$LDD" | grep -q "core-10\.0" || echo "WARNING: no library resolved to core-10.0 in ldd (static link or other path?): read $R/knmake-ldd.txt" | tee -a "$OUT"
sha256sum "$B/strata" | tee "$R/knmake-strata.sha256" | tee -a "$OUT"
ls -l --time-style=+%F_%T "$B/strata" | cut -c1-140 | tee -a "$OUT"
timeout -k 10 60 "$B/strata" --version 2>&1 | head -3 | tee -a "$OUT"
# 5. proof strings of the two switches (an arm whose line is missing from the binary would be inert)
for s in "native_h11p tile group of %d tokens on (STRATA_NH_TILE=%d)" "RDNA dense GEMV unroll %d on (STRATA_RDNA_UNR=%d, up to 8 columns)"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ $BAD -eq 0 ] || fail 1 "part failed (strata is usable only if the USABLE line says ok; failed tests: [${TESTS_BAD# }]; a missing proof string means the arm of that switch would be inert): read the lines above"
echo 0 > "$R/knmake.rc"
echo "KNMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
