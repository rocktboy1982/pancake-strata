#!/bin/sh
# q4h_run.sh STAGE [--check]  - the Qwen4 hybrid / robustness screens of branch port/v0227-qwen4 (specs 1930 / 1931 / 1932).  PC-written 2026-12-06, NOT RUN, NOT queued.
#   q4xmk     build the branch tree (dev-v0227 + 3 switches) at -DSTRATA_GEOMETRY=q4_lite for HIP gfx1100 on ROCm 10.2: worktree $D/q4xwt, build dir $D/build-q4x-102   (CPU only, ESTIMATE 20-45 min like q4make)
#   q4xnan    spec 1931  STRATA_NAN_CTX / STRATA_NAN_RESTART on the shipped K=3 config + the 4-row cap; cases short edit long32k          (ESTIMATE 15-25 min incl. restarts)
#   q4xadapt  spec 1930  STRATA_SPEC_ADAPT_MTP vs base + base-late, short + edit                                                          (ESTIMATE 15-20 min)
#   q4xple    spec 1932  PLE locked vs mmap + STRATA_PLE_WARM on the 31K read                                                              (ESTIMATE 15-25 min)
# ORDER the owner should queue them (nothing here queues anything): the queued q4d stages FIRST (q4dnan decides whether the MTP windows are usable at all, q4dminp and q4dple decide whether
#   xadapt / xple are worth a start); then q4xmk, q4xnan (parity of the restart rule + the context lines), q4xadapt only if q4dminp showed a cutoff effect, q4xple only after q4dple's PLE state lines were read.
# Source of the build: a bundle of branch port/v0227-qwen4 made on the PC: $D/nb/q4h27.bundle (ref refs/heads/port/v0227-qwen4) + head file $D/nb/q4h27.head (the sha the bundle must give).
# Uses the Qwen4 package files of the box (q4 / q4d): q4_common.sh (say / finish / need_nvme / busy, PY, ROCM) and the preset route; the harness is the branch tree itself (tools/pancake/abtest.py of dev-v0227).
# Guards (nothing started): rc 2 inputs, rc 3 floors / busy.  Last line Q4X_DONE stage=NAME rc=N.  The stage line must not contain the gate words: run it as `sh /abs/q4h_run.sh NAME`.
set -u
STAGE=${1:-}; MODE=${2:-}
case "$STAGE" in q4xmk|q4xnan|q4xadapt|q4xple) ;; *) echo "usage: sh q4h_run.sh q4xmk|q4xnan|q4xadapt|q4xple [--check]"; exit 2;; esac
D=${Q4X_D:-/home/dan/clone-of-d/pancake-box/leads-test}
. "${Q4_Q:-$D/q4}/q4_common.sh"                # D Q R QR PY ROCM say finish need_nvme busy (STAGE selects the log and the rc file)
XR=$R/q4x; mkdir -p "$XR"; QR=$XR              # logs of this package: results/q4x
XT=$D/q4xwt; XB=$D/build-q4x-102; XEXE=$XB/strata
BND=${Q4X_BND:-$D/nb/q4h27.bundle}; HEADF=${Q4X_HEADF:-$D/nb/q4h27.head}
CM=${Q4_CMAKE:-/home/linuxbrew/.linuxbrew/bin/cmake}; NINJA=${Q4_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}; JOBS=${Q4_JOBS:-8}
need_nvme
if [ "$STAGE" = q4xmk ]; then
  busy && { say "ERROR box busy: not starting a build"; finish 3; }
  [ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF (made on the PC: git bundle create q4h27.bundle port/v0227-qwen4; git rev-parse port/v0227-qwen4 > q4h27.head)"; finish 2; }
  [ -x "$CM" ] && [ -x "$NINJA" ] && [ -d "$ROCM/lib" ] || { say "ERROR no cmake / ninja / $ROCM/lib"; finish 2; }
  [ "$MODE" = "--check" ] && { say "check only: inputs present"; echo "Q4X_DONE stage=$STAGE rc=0 (check)"; exit 0; }
  cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
  git bundle verify -q "$BND" > "$XR/q4xmk.verify.txt" 2>&1 || { say "ERROR bundle does not verify"; finish 2; }
  git fetch -q -f "$BND" "refs/heads/port/v0227-qwen4:refs/heads/nbq4x" || { say "ERROR bundle fetch"; finish 2; }
  [ "$(git rev-parse nbq4x)" = "$(cat "$HEADF")" ] || { say "ERROR head of nbq4x $(git rev-parse nbq4x) is not $(cat "$HEADF")"; finish 2; }
  [ -d "$XT" ] || git worktree add -q --detach "../q4xwt" nbq4x || { say "ERROR worktree add"; finish 2; }
  git -C "$XT" checkout -q -f --detach nbq4x; git -C "$XT" log --oneline -1 | tee "$R/q4xmk-head.txt"
  grep -q -a -F "STRATA_NAN_RESTART" "$XT/terminal/data/settings-register.json" || { say "ERROR the tree lacks the q4h27 switches"; finish 2; }
  export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_PATH=$ROCM HIP_VISIBLE_DEVICES=0
  HIPDIR=$(dirname "$(find "$ROCM" -name hip-config.cmake 2>/dev/null | head -1)"); HLTDIR=$(dirname "$(find "$ROCM" -name hipblaslt-config.cmake 2>/dev/null | head -1)")
  mkdir -p "$XB"; say "configure start $(date +%T)"
  $CM -S "$XT/engine" -B "$XB" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
    -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" -Dhip_DIR="$HIPDIR" -Dhipblaslt_DIR="$HLTDIR" > "$XB/configure.log" 2>&1 \
    || { tail -20 "$XB/configure.log"; say "ERROR configure failed"; finish 1; }
  [ -z "$(grep -n 'core-10\.0' "$XB/CMakeCache.txt" "$XB/build.ninja" 2>/dev/null | head -1)" ] || { say "ERROR purity gate: core-10.0 named in the configuration"; finish 4; }
  grep -q "strata: compiled geometry q4_lite" "$XB/configure.log" || { say "ERROR geometry is not q4_lite"; finish 1; }
  say "build start $(date +%T)"; nice -n 10 $CM --build "$XB" --target strata -j"$JOBS" > "$XB/build.log" 2>&1; brc=$?
  say "build rc=$brc"; [ "$brc" = 0 ] && [ -x "$XEXE" ] || { grep -E "error:|undefined" "$XB/build.log" | head -20 | cut -c1-240; finish 1; }
  sha256sum "$XEXE" | tee "$R/q4xmk.sha256"
  for s in STRATA_NAN_RESTART STRATA_NAN_CTX STRATA_SPEC_ADAPT_MTP; do n=$(grep -a -c "$s" "$XEXE"); say "binary names $s: $n (0 = the switch is not in this binary)"; done
  say "Q4XMK_USABLE strata=ok"; finish 0
fi
# ---- the screens
case "$STAGE" in q4xnan) SPECN=1931-q4h-nan-ctx-restart; CAP=2400; TIER=screen;; q4xadapt) SPECN=1930-q4h-spec-adapt-mtp; CAP=1800; TIER=screen;; q4xple) SPECN=1932-q4h-ple-warm-long32k; CAP=2400; TIER=screen;; esac
[ -x "$XEXE" ] || { say "ERROR no $XEXE (stage q4xmk first)"; finish 2; }
[ -f "$R/q4xmk.rc" ] && [ "$(cat "$R/q4xmk.rc")" = 0 ] || { say "ERROR q4xmk.rc is not 0"; finish 2; }
[ "$(cat "$R/q4proof.rc" 2>/dev/null)" = 0 ] || { say "ERROR results/q4proof.rc is not 0 (the Qwen4 pack and the MTP route are not proven)"; finish 2; }
[ -f "$XT/bench/specs/$SPECN.json" ] && [ -f "$XT/tools/pancake/abtest.py" ] || { say "ERROR the tree $XT lacks the spec or the harness"; finish 2; }
busy && { say "ERROR box busy"; finish 3; }
[ "$MODE" = "--check" ] && { say "check only: inputs present"; echo "Q4X_DONE stage=$STAGE rc=0 (check)"; exit 0; }
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=0 TMPDIR=$D/tmp
mkdir -p "$TMPDIR"; STAMP=$(date +%Y%m%d-%H%M%S)
( cd "$XT" && "$PY" tools/pancake/spec_lint.py --dir "$XT/bench/specs" --quiet > "$XR/$STAGE-$STAMP.lint" 2>&1 ); say "spec_lint rc=$? ($(tail -1 "$XR/$STAGE-$STAMP.lint" | cut -c1-100))"
: > "$XR/engine.log"
{ echo "Q4X_HEADER stage=$STAGE spec=$SPECN stamp=$STAMP tier=$TIER"; echo "binary=$XEXE sha256=$(sha256sum "$XEXE" | cut -d' ' -f1) head=$(head -1 "$R/q4xmk-head.txt" 2>/dev/null)"
  echo "rocm=$ROCM memlock_kb=$(ulimit -l) nvme_free_gib=$(free_gib "$NVME")"; } | tee "$XR/$STAGE-$STAMP.header"
say "abtest start $(date +%T) (timeout $CAP s)"
( cd "$XT" && timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "bench/specs/$SPECN.json" --tier screen --reps 1 --retries 0 --out "$XR/$STAGE-$STAMP.jsonl" > "$XR/$STAGE-$STAMP.stdout" 2>&1 ); arc=$?
say "abtest rc=$arc (124 = the cap ended it)"
cp -p "$XR/engine.log" "$XR/$STAGE-$STAMP.engine.log" 2>/dev/null
[ -s "$XR/$STAGE-$STAMP.engine.log" ] || { say "ERROR no engine log lines (see $XR/$STAGE-$STAMP.stdout)"; finish 7; }
"$PY" -I "$XT/tools/pancake/box_queue/q4h27/q4h_sum.py" "$XR/$STAGE-$STAMP.engine.log" > "$XR/$STAGE-$STAMP.summary" 2>&1; cut -c1-240 "$XR/$STAGE-$STAMP.summary" | tee -a "$XR/$STAGE.log"
say "free: nvme $(free_gib "$NVME") GiB"
echo "Q4X_DONE stage=$STAGE rc=$arc"; finish "$arc"
