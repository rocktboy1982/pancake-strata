#!/bin/sh
# q3kmake.sh (stage q3kmake): build branch tx-q3k (the Q3_K wave32 variants: STRATA_RDNA_Q3K=exact, _REPACK, _HOIST, _FUSE) into its OWN build dir $D/build-q3k, run the host test and the
# GPU parity test rdna_q3k_exact_parity (bitwise against the generic Q3_K kernel).  PROPOSAL, NOT RUN, NOT QUEUED.
# Source: a git bundle of branch tx-q3k at $D/q3kbuild/tx-q3k.bundle (the PC writes it after the final push); the head must be EXPECT_HEAD (no default: set it from the PC report).
# Own state only: worktree $D/q3kwt (detached), ref refs/heads/q3khead in $D/wt, build dir $D/build-q3k, results/q3kmake*.  Never build-p24 / build-q20 / q20wt / any queue.
# Steps: 1 refusals (disk < 30 GiB: rc 3; any engine / test / build / profiler running: rc 3) 2 verify bundle, fetch, worktree, head check, files present
#        3 configure (build4.sh recipe, ROCm 10.0, gfx1100, tests ON) + one target per call: strata, rdna_q3k_decode_test, rdna_q3k_exact_parity
#        4 host test run (rc 0 pass); GPU parity run (rc 0 pass, rc 77 SKIP is NOT a pass for this stage: it is reported as rc 8)
#        5 proof strings in the binary: STRATA_RDNA_Q3K_REPACK, STRATA_RDNA_Q3K_HOIST, STRATA_RDNA_Q3K_FUSE, rdna.mmvq.kq_q3k_exact
# ESTIMATE (not measured): strata 20-45 min (incremental after the first build of the dir), two small targets 2-5 min, parity test run < 10 min (6 shapes x 16 column counts x ~20 launches).  quiet_min 30.
# Disk: a new build dir ~1.7 GB (ESTIMATE) + worktree ~0.5 GB.  Output: $R/q3kmake.txt, $R/q3kmake.rc (0 = strata built, host test PASS, parity PASS, proofs present).  Last line: Q3KMAKE_DONE rc=N
# Stage line:   q3kmake|30|sh $D/q3kbuild/q3kmake.sh        (overrides for the stub dry-run: Q3K_D Q3K_CM Q3K_NINJA Q3K_RK Q3K_SKIP_BUSY=1)
set -u
D=${Q3K_D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results; mkdir -p "$R"; OUT=$R/q3kmake.txt
B=$D/build-q3k
WT=$D/q3kwt
BUNDLE=$D/q3kbuild/tx-q3k.bundle
EXPECT_HEAD=${EXPECT_HEAD:-}
JOBS=${JOBS:-8}
CM=${Q3K_CM:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${Q3K_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}
RK=${Q3K_RK:-/opt/rocm/core-10.0}
fail() { echo "ERROR q3kmake: $2" | tee -a "$OUT"; echo "$1" > "$R/q3kmake.rc"; echo "Q3KMAKE_DONE rc=$1" | tee -a "$OUT"; exit "$1"; }
: > "$OUT"
echo "q3kmake $(date '+%F %T')" | tee -a "$OUT"
[ -n "$EXPECT_HEAD" ] || fail 2 "EXPECT_HEAD is not set (the commit of branch tx-q3k the PC report names)"
FREE_GB=$(df -BG "$D" | tail -1 | awk '{gsub("G","",$4); print $4}')
echo "free disk on $D: ${FREE_GB} GB" | tee -a "$OUT"
[ "${FREE_GB:-0}" -ge 30 ] || fail 3 "free disk ${FREE_GB} GB < 30 GB: refusing to build"
if [ "${Q3K_SKIP_BUSY:-0}" != 1 ] && pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[n]inja|[s]trata-inkling" >/dev/null 2>&1; then
  fail 3 "the box is busy: not starting"
fi
[ -f "$BUNDLE" ] || fail 2 "no $BUNDLE"
{ [ -d "$D/wt/.git" ] || [ -f "$D/wt/.git" ]; } || fail 2 "no git checkout $D/wt"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -x "$CM" ] || fail 2 "no cmake at $CM"
[ -x "$NINJA" ] || fail 2 "no ninja at $NINJA"
[ -f "$D/build4.sh" ] || fail 2 "no $D/build4.sh"
grep -q "CMAKE_HIP_ARCHITECTURES=gfx1100" "$D/build4.sh" && grep -q "core-10.0" "$D/build4.sh" || fail 2 "$D/build4.sh is not the gfx1100 / ROCm 10.0 recipe: read it first"
git -C "$D/wt" bundle verify "$BUNDLE" >> "$OUT" 2>&1 || fail 4 "bundle does not verify"
git -C "$D/wt" fetch -q -f "$BUNDLE" tx-q3k:refs/heads/q3khead >> "$OUT" 2>&1 || fail 4 "fetch from the bundle failed"
HEAD_NOW=$(git -C "$D/wt" rev-parse refs/heads/q3khead)
echo "q3khead = $HEAD_NOW" | tee -a "$OUT"
[ "$HEAD_NOW" = "$EXPECT_HEAD" ] || fail 5 "bundle head $HEAD_NOW != expected $EXPECT_HEAD"
[ -d "$WT" ] || git -C "$D/wt" worktree add -q --detach "$WT" q3khead >> "$OUT" 2>&1 || fail 5 "cannot add worktree $WT"
git -C "$WT" checkout -q -f --detach q3khead >> "$OUT" 2>&1 || fail 5 "checkout in $WT failed"
git -C "$WT" log --oneline -1 | tee "$R/q3kmake-head.txt" | tee -a "$OUT"
for x in engine/src/kernels/rdna_q3k_exact_parity.cpp engine/include/strata/kernels/rdna_q3k_decode.hpp tools/pancake/q3k_census.py; do
  [ -f "$WT/$x" ] || fail 5 "$x not in the checked-out tree: wrong bundle?"
done
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
ln -sfn "$B" "$WT/build-hip"
mkdir -p "$B"
echo "== configure $B $(date +%T)" | tee -a "$OUT"
"$CM" -S "$WT/engine" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
  -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=16 -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$RK/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$RK > "$B/configure.log" 2>&1 || { tail -20 "$B/configure.log" | tee -a "$OUT"; fail 6 "configure failed (see $B/configure.log)"; }
grep -q "Configuring done" "$B/configure.log" && grep -q "Generating done" "$B/configure.log" || fail 6 "configure did not say Configuring done / Generating done"
BAD=0
build_target() {
  echo "== build target $1 $(date +%T)" | tee -a "$OUT"
  nice -n 10 "$CM" --build "$B" -j"$JOBS" --target "$1" > "$B/build-$1.log" 2>&1
  r=$?; echo "target $1 rc=$r" | tee -a "$OUT"; echo $r > "$R/q3kmake-$1.rc"
  if [ $r -ne 0 ]; then grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -8 | cut -c1-240 | tee -a "$OUT"; fi
  return $r
}
build_target strata && [ -x "$B/strata" ] || fail 7 "strata did not build (see $B/build-strata.log)"
HOST_RC=NA; GPU_RC=NA
for t in rdna_q3k_decode_test rdna_q3k_exact_parity; do
  build_target "$t" || { BAD=1; continue; }
  exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
  [ -n "$exe" ] || { echo "TEST $t: built but no binary found" | tee -a "$OUT"; BAD=1; continue; }
  if [ "$t" = rdna_q3k_exact_parity ]; then
    STRATA_RDNA_Q6K=1 timeout -k 10 1200 "$exe" > "$R/q3kmake-$t.txt" 2>&1; r=$?; GPU_RC=$r
  else
    timeout -k 10 900 "$exe" > "$R/q3kmake-$t.txt" 2>&1; r=$?; HOST_RC=$r
  fi
  echo "TEST $t rc=$r: $(tail -1 "$R/q3kmake-$t.txt" | cut -c1-200)" | tee -a "$OUT"
  [ "$r" -eq 0 ] || BAD=1
done
echo "RESULT: host_test_rc=$HOST_RC gpu_parity_rc=$GPU_RC (rc 77 on the parity test = skipped = NOT a pass: read $R/q3kmake-rdna_q3k_exact_parity.txt)" | tee -a "$OUT"
LDD=$(ldd "$B/strata" 2>&1)
echo "$LDD" | grep -q "core-10\.2" && fail 7 "ldd resolves a ROCm 10.2 library: this build must be pure 10.0"
sha256sum "$B/strata" | tee "$R/q3kmake-strata.sha256" | tee -a "$OUT"
for s in "STRATA_RDNA_Q3K_REPACK" "STRATA_RDNA_Q3K_HOIST" "STRATA_RDNA_Q3K_FUSE" "rdna.mmvq.kq_q3k_exact" "STRATA_RDNA_Q3K=%s repack=%d"; do
  n=$(grep -a -c -F -- "$s" "$B/strata"); echo "binary proof '$s' matches=$n" | tee -a "$OUT"; [ "${n:-0}" -ge 1 ] || { BAD=1; echo "MISSING proof string: $s" | tee -a "$OUT"; }
done
[ "$GPU_RC" = 0 ] || fail 8 "the GPU parity test did not pass (rc=$GPU_RC)"
[ $BAD -eq 0 ] || fail 1 "a target, test or proof string failed: read the lines above"
echo 0 > "$R/q3kmake.rc"
echo "Q3KMAKE_DONE rc=0" | tee -a "$OUT"; exit 0
