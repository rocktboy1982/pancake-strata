#!/bin/sh
# ink_fast_mk.sh (stage inkfastbuild): builds the Inkling engine of branch tx-inkfast (= ink-all head a28e4c0e5 + the five STRATA_INK_FAST_<NAME> sub-switches of STRATA_INK_GFX11_FAST, every one default OFF)
# in its OWN new dirs: source $D/inkwt-fast (new git repo), build dir $D/build-ink-fast, binary $D/bin/ink-fast.bin.  Nothing of inkwt / build-ink / bin/ink-all.bin is touched.
# GENERATED from chain2/ink_buildall.sh by text substitution (names, bundle, proofs); the original text follows.  Box job, NOT RUN.
#   source: the FULL base bundle $IK/all/ink-all-full.bundle (head a28e4c0e5) is fetched first (it carries the prerequisite objects), then the THIN bundle $IK/fast/ink-fast.bundle (a28e4c0e5..tx-inkfast).
#   own rc / result names: results/ink/inkfastbuild*.rc, ink_fast_bin.sha256, inkfastbuild-*.txt.  Last line INKFASTBUILD_DONE rc=N.  ESTIMATE (not measured): as inkbuildall2 (2 min measured: the build dir
#   there was new too; the second build of a new dir compiles the same objects).  Quiet minutes 10.
# ink_buildall.sh (stage inkfastbuild): builds the Inkling engine of branch ink-all (ink-port1 + ink-fuse + ink-r2 + ink-cap + combination rules, every switch default OFF) from ONE source into
# its OWN worktree and its OWN build dir, so no Inkling stage depends on p24wt / build-p24 (the Qwen and Q2_0 stages keep using those).  Box job, NOT RUN (PC session 2026-12-03, repair of the failed
# inkport1make / inkfusemake chain).  Replaces: inkport1make, inkfusemake, inkcapmake, inkr2make, inkallmake.
#   1. refuses below the disk floor (25 GiB after the work: needs 27 GiB free to start; env INK_FLOOR_GIB; this stage adds about 2 GiB) and when an engine / test / tuner runs (rc 3).
#   2. $D/bin/stock-inkling.bin: a stable copy of the SHIPPED baseline binary (the one stages inkbuild / inkbase / inkbasehttp measured): taken from build-p24/src/inkling2/strata-inkling.before-port1 or
#      strata-inkling, whichever has the sha256 recorded by stage inkbuild in results/ink/ink_bin.sha256; never overwritten; refuses (rc 6) when neither matches.
#   3. source: $D/inkwt-fast is a NEW, independent git repo (git init + fetch from the FULL bundle $IK/all/ink-all-full.bundle, no prerequisites, not tied to $D/wt's shallow history); detached checkout of
#      the bundle's ink-all branch.  Re-running fetches again and re-checks out (idempotent).  Env INK_BUNDLE overrides the bundle, INK_REF the branch name inside it (default ink-all).
#   4. configure a NEW build dir $D/build-ink with the options COPIED (read only) from build-p24/CMakeCache.txt (every STRATA_* BOOL/STRING, the *_FLAGS_RELEASE, the HIP arch, hip_DIR, hipblaslt_DIR,
#      ROCm core-10.0 compiler / prefix), so the only difference to the shipped binary's build is the source tree.  A CMake error (like the duplicate target of 2026-12-03) fails HERE in seconds
#      without touching any other build dir.
#   5. one target per call, per-target rc in $RES/inkfastbuild-<target>.rc: strata-inkling, then the host tests ink_hip_port1_test ink_hip_promote_policy_test ink_hip_cap_test ink_hip_combo_test (built, then run).
#   6. the binary is copied to $D/bin/ink-all.bin (temp + rename; an older different copy is kept as ink-all.bin.prev-<sha8>), sha256 in $RES/ink_fast_bin.sha256, the commit in $RES/inkfastbuild-head.txt;
#      ldd gate: the HIP libraries must resolve under /opt/rocm/core-10.0; proof strings of every switch family must be in the binary.
#   7. last lines:  USABLE: inkling=ok|FAILED tests=ok|FAILED(names) proofs=ok|FAILED   and  INKFASTBUILD_DONE rc=N.
#      $RES/inkfastbuild.rc (and, for the ink-all scripts, inkallmake.rc) = 0 only when the BINARY is usable (built, ldd ok, proofs ok); a failed host test makes the stage exit 1 but does not block the box
#      stages (it is named in USABLE and in $RES/inkfastbuild-tests.rc).
# ESTIMATE (NOT measured; from build-p24's .ninja_log: ink_hip_backend 48 s, ink_main 14 s, cpu backend 11 s, all else under 2 s each): configure 1-2 min, strata-inkling 3-8 min on -j8 (new dir: the core
# libs build too), 4 host tests 1-2 min, tests run < 5 s.  Stage quiet_min 1 (the waiter would otherwise think a 3 min compile silent: use 10).
INK_BIN=/home/dan/clone-of-d/pancake-box/leads-test/bin/ink-fast.bin; export INK_BIN   # the chain common file takes BIN from here (default would be ink-all.bin)
. /home/dan/clone-of-d/pancake-box/leads-test/inkling/chain2/ink_chain_common.sh
OUTF=$RES/inkfastbuild.txt
B=$D/build-ink-fast; INKWT=$D/inkwt-fast; REFCACHE=$D/build-p24/CMakeCache.txt
CM=/home/linuxbrew/.linuxbrew/bin/cmake
RK=/opt/rocm/core-10.0
JOBS=${JOBS:-8}
BASEB=${INK_BASE_BUNDLE:-$IK/all/ink-all-full.bundle}; BUNDLE=${INK_BUNDLE:-$IK/fast/ink-fast.bundle}; REF=${INK_REF:-tx-inkfast}
USABLE_INK=FAILED; USABLE_TESTS=FAILED; USABLE_PROOFS=FAILED
usable() { echo "USABLE: inkling=$USABLE_INK tests=$USABLE_TESTS proofs=$USABLE_PROOFS"; }
fail() { echo "ERROR inkfastbuild: $2"; usable; echo "$1" > "$RES/inkfastbuild.rc"; echo "INKFASTBUILD_DONE rc=$1"; exit "$1"; }
mkdir -p "$D/bin"
say "inkfastbuild start; bundle $BUNDLE; source $INKWT; build dir $B; ROCm $RK"
[ -x "$CM" ] || fail 2 "no cmake $CM"
[ -d "$RK/lib" ] || fail 2 "no ROCm tree $RK/lib"
[ -f "$REFCACHE" ] || fail 2 "no $REFCACHE (read only: the options are copied from it)"
[ -f "$BASEB" ] || fail 2 "no base bundle $BASEB"
[ -f "$BUNDLE" ] || fail 2 "no bundle $BUNDLE (scp it: PC scratchpad inkfast/ink-fast.bundle)"
FLOOR_GIB=${INK_FLOOR_GIB:-25}   # the box rule: at least 25 GiB free after the work; this stage adds about 2 GiB (source 0.15 + bundle 0.19 + build ~1.7), so it needs 27 GiB to start
f=$(free_bytes "$D"); [ "$f" -gt $(( (FLOOR_GIB + 2) * 1073741824 )) ] || fail 3 "free disk $((f / 1073741824)) GiB: under the ${FLOOR_GIB} GiB floor + 2 GiB for this stage"
if pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof|[s]trata-inkling" >/dev/null 2>&1; then fail 3 "the box is busy (engine / test / tuner running): not starting"; fi
NINJA=$(grep "^CMAKE_MAKE_PROGRAM:" "$REFCACHE" | head -1 | cut -d= -f2-); [ -x "$NINJA" ] || NINJA=/home/dan/clone-of-d/src/Strata/.venv/bin/ninja
[ -x "$NINJA" ] || fail 2 "no ninja ($NINJA)"
# ---- 2. the stable stock binary
if [ ! -x "$STOCK_BIN" ]; then
  want=$(awk '{print $1}' "$RES/ink_bin.sha256" 2>/dev/null | head -1)
  [ -n "$want" ] || fail 6 "no $RES/ink_bin.sha256 (stage inkbuild): cannot tell which binary is the baseline"
  found=""
  for c in "$D/build-p24/src/inkling2/strata-inkling.before-port1" "$D/build-p24/src/inkling2/strata-inkling"; do
    [ -x "$c" ] && [ "$(sha256sum "$c" | awk '{print $1}')" = "$want" ] && { found=$c; break; }
  done
  [ -n "$found" ] || fail 6 "neither build-p24 binary has the baseline sha256 $want: the baseline binary is lost, do not guess"
  cp -p "$found" "$STOCK_BIN.tmp" && mv "$STOCK_BIN.tmp" "$STOCK_BIN" || fail 6 "cannot copy the stock binary"
  say "stock binary kept: $STOCK_BIN (from $found)"
fi
sha256sum "$STOCK_BIN" | tee "$RES/stock-inkling.sha256"
# ---- 3. source
[ -d "$INKWT/.git" ] || { mkdir -p "$INKWT" && git -C "$INKWT" init -q || fail 5 "git init $INKWT failed"; }
git -C "$INKWT" fetch -q -f "$BASEB" "ink-all:refs/heads/inkall-base" || fail 5 "base bundle fetch failed"
git -C "$INKWT" bundle verify "$BUNDLE" > "$RES/inkfastbuild-bundle-verify.txt" 2>&1 || { cat "$RES/inkfastbuild-bundle-verify.txt"; fail 4 "bundle verify failed"; }
git -C "$INKWT" bundle list-heads "$BUNDLE" | grep -q "refs/heads/$REF\$" || { git -C "$INKWT" bundle list-heads "$BUNDLE"; fail 4 "branch $REF is not in the bundle"; }
git -C "$INKWT" fetch -q -f "$BUNDLE" "$REF:refs/heads/inkfast" || fail 5 "bundle fetch failed"
git -C "$INKWT" checkout -q -f --detach inkfast || fail 5 "checkout of inkfast in $INKWT failed"
git -C "$INKWT" log --oneline -1 | tee "$RES/inkfastbuild-head.txt"
git -C "$INKWT" rev-parse HEAD >> "$RES/inkfastbuild-head.txt"
[ -n "${INK_EXPECT:-}" ] && { case "$(git -C "$INKWT" rev-parse HEAD)" in "$INK_EXPECT"*) ;; *) fail 5 "head is not the expected $INK_EXPECT";; esac; }
for x in engine/src/inkling2/hip/ink_hip_combo.h engine/src/inkling2/hip/ink_hip_cap.h engine/src/inkling2/hip/ink_hip_decfuse.hip.h engine/src/inkling2/hip/ink_hip_port1.h engine/src/inkling2/hip/ink_hip_strixhalo_cfg.hpp engine/tests/core/ink_hip_cap_test.cpp engine/tests/core/ink_hip_combo_test.cpp terminal/serve/server.py bench/corpus/src; do [ -e "$INKWT/$x" ] || fail 5 "$x not in the checked-out tree (wrong branch?)"; done
# a duplicate registration is what broke inkport1make: name it before CMake does (grep only: a name registered twice in the same file outside if/else is a candidate)
for n in ink_hip_port1_test ink_hip_cap_test ink_hip_combo_test ink_hip_promote_policy_test; do
  c=$(grep -c "add_executable($n " "$INKWT/engine/CMakeLists.txt"); [ "$c" -le 1 ] || fail 5 "add_executable($n registered $c times in engine/CMakeLists.txt"
done
# ---- 4. configure
export PATH=$RK/bin:$PATH LD_LIBRARY_PATH=$RK/lib ROCM_PATH=$RK HIP_PATH=$RK HIP_VISIBLE_DEVICES=0
cache() { grep "^$1:" "$REFCACHE" | head -1 | cut -d= -f2-; }
OPTS=""; : > "$RES/inkfastbuild-config.txt"
for n in $(grep -E "^STRATA_[A-Za-z0-9_]+:(BOOL|STRING)=" "$REFCACHE" | cut -d: -f1 | sort -u); do
  case "$n" in STRATA_BUILD_TESTS|STRATA_BUILD_INKLING|STRATA_BUILD_INKLING2|STRATA_ENABLE_HIP) continue;; esac
  v=$(cache "$n"); OPTS="$OPTS -D$n=$v"; echo "$n=$v" >> "$RES/inkfastbuild-config.txt"
done
OPTS="$OPTS -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_INKLING=ON -DSTRATA_BUILD_INKLING2=ON -DSTRATA_ENABLE_HIP=ON"
CXXF=$(cache CMAKE_CXX_FLAGS_RELEASE); HIPF=$(cache CMAKE_HIP_FLAGS_RELEASE); [ -n "$CXXF" ] || CXXF="-O3 -DNDEBUG"; [ -n "$HIPF" ] || HIPF="-O3 -DNDEBUG"
ARCHS=$(cache CMAKE_HIP_ARCHITECTURES); [ -n "$ARCHS" ] || ARCHS=gfx1100
HIPDIR=$(cache hip_DIR); HLTDIR=$(cache hipblaslt_DIR); [ -n "$HIPDIR" ] || HIPDIR=$RK/lib/cmake/hip; [ -n "$HLTDIR" ] || HLTDIR=$RK/lib/cmake/hipblaslt
echo "ARCH=$ARCHS CXX_FLAGS_RELEASE='$CXXF' HIP_FLAGS_RELEASE='$HIPF' hip_DIR=$HIPDIR hipblaslt_DIR=$HLTDIR" | tee -a "$RES/inkfastbuild-config.txt"
mkdir -p "$B"; say "configure start"
# shellcheck disable=SC2086
$CM -S "$INKWT/engine" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=$CXXF" "-DCMAKE_HIP_FLAGS_RELEASE=$HIPF" $OPTS \
  -DCMAKE_HIP_ARCHITECTURES=$ARCHS -DCMAKE_HIP_COMPILER=$RK/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$RK -Dhip_DIR=$HIPDIR -Dhipblaslt_DIR=$HLTDIR > "$B/configure.log" 2>&1 \
  || { grep -A6 "CMake Error" "$B/configure.log" | head -30; tail -5 "$B/configure.log"; fail 7 "configure failed (see $B/configure.log)"; }
grep -E "^(CMAKE_HOME_DIRECTORY|STRATA_BUILD_INKLING|STRATA_ENABLE_HIP|CMAKE_HIP_ARCHITECTURES|CMAKE_HIP_COMPILER|CMAKE_PREFIX_PATH):" "$B/CMakeCache.txt"
say "configure done"
# ---- 5. targets, one per call
build_target() { # $1 target -> rc file
  T0=$(date +%s); nice -n 10 $CM --build "$B" --target "$1" -j$JOBS > "$B/build-$1.log" 2>&1; r=$?
  echo "$r" > "$RES/inkfastbuild-$1.rc"
  say "target $1 rc=$r in $(( $(date +%s) - T0 )) s"
  [ $r -eq 0 ] || { grep -E "error:|^FAILED|undefined (reference|symbol)" "$B/build-$1.log" | head -15 | cut -c1-240; tail -3 "$B/build-$1.log"; }
  return $r
}
build_target strata-inkling && INK_OK=1 || INK_OK=0
BADT=""
for t in ink_hip_port1_test ink_hip_promote_policy_test ink_hip_cap_test ink_hip_combo_test; do
  if build_target $t; then
    exe=$(find "$B" -maxdepth 4 -name "$t" -type f -perm -u+x | head -1)
    if [ -n "$exe" ] && "$exe" > "$RES/inkfastbuild-$t.txt" 2>&1; then say "$t: ok: $(tail -1 "$RES/inkfastbuild-$t.txt" | cut -c1-120)"; else say "$t: RUN FAILED: $(tail -3 "$RES/inkfastbuild-$t.txt" 2>/dev/null | tr '\n' ' ' | cut -c1-300)"; BADT="$BADT $t"; fi
  else BADT="$BADT $t"; fi
done
[ -z "$BADT" ] && USABLE_TESTS=ok || USABLE_TESTS="FAILED($BADT )"
if [ -z "$BADT" ]; then echo 0 > "$RES/inkfastbuild-tests.rc"; else echo 1 > "$RES/inkfastbuild-tests.rc"; fi
[ $INK_OK = 1 ] || fail 7 "target strata-inkling failed (build log $B/build-strata-inkling.log); the shipped binary $STOCK_BIN is untouched"
# ---- 6. binary
SRCBIN=$B/src/inkling2/strata-inkling
[ -x "$SRCBIN" ] || fail 7 "$SRCBIN missing after the build"
new=$(sha256sum "$SRCBIN" | awk '{print $1}')
if [ -x "$BIN" ] && [ "$(sha256sum "$BIN" | awk '{print $1}')" != "$new" ]; then cp -p "$BIN" "$BIN.prev-$(sha256sum "$BIN" | cut -c1-8)"; fi
cp -p "$SRCBIN" "$BIN.tmp" && mv "$BIN.tmp" "$BIN" || fail 7 "cannot install $BIN"
sha256sum "$BIN" | tee "$RES/ink_fast_bin.sha256"; ls -l --time-style=+%F_%T "$BIN" | cut -c1-120
timeout -k 10 60 "$BIN" --version 2>&1 | head -3
ldd "$BIN" > "$RES/inkfastbuild-ldd.txt" 2>&1; BAD=0
for lib in libamdhip64 libhipblaslt libhsa-runtime64; do
  line=$(grep "$lib" "$RES/inkfastbuild-ldd.txt" | head -1); [ -n "$line" ] || { echo "ldd: $lib not linked"; continue; }
  p=$(echo "$line" | awk '{print $3}'); rp=$(readlink -f "$p" 2>/dev/null)
  case "$rp" in "$RK"/*) echo "ldd OK   $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp"; BAD=1;; esac
done
grep -q "not found" "$RES/inkfastbuild-ldd.txt" && { grep "not found" "$RES/inkfastbuild-ldd.txt"; BAD=1; }
[ $BAD = 0 ] || fail 7 "ldd gate failed ($RES/inkfastbuild-ldd.txt)"
PB=0
for s in "combination: bit-exact against the stock build = " "STRATA_INK_GFX11_FAST=1: Strix Halo fast set" "STRATA_INK_FAST_CHUNK" "STRATA_INK_FAST_ATTN_SWA" "STRATA_INK_FAST_ATTN_GLOBAL" "STRATA_INK_FAST_LOOPCTRL" "STRATA_INK_FAST_FLUSH" "[ink-halo] STRATA_INK_FAST_%s=1 (%s): %s" "STRATA_INK_GQA_SHARED=1: global-visit attention" "STRATA_INK_DEC_SPLITS="; do
  grep -a -q -F "$s" "$BIN" && echo "proof string present: $s" || { echo "proof string MISSING: $s"; PB=1; }
done
USABLE_INK=ok; [ $PB = 0 ] && USABLE_PROOFS=ok
[ $PB = 0 ] || fail 7 "proof strings missing in the binary (stale source or wrong branch)"
echo 0 > "$RES/inkfastbuild.rc"
du -sh "$B" "$INKWT" 2>/dev/null
usable
[ "$USABLE_TESTS" = ok ] && { echo "INKFASTBUILD_DONE rc=0"; exit 0; }
echo "INKFASTBUILD_DONE rc=1 (binary ok, host test failure: see USABLE)"; exit 1
