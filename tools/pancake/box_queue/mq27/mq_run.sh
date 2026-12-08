#!/bin/sh
# mq_run.sh STAGE  - the MMQ / int8-WMMA prompt-GEMM package of branch port/v0227-mmq.  PC-written 2026-12-06 (owner: "build the MMQ kernels, performance approach"; follow-up:
#   "HIP builds have no MMQ kernels at all: fix"), NOT RUN, nothing queued.  Gate words live only in this file, never in a stage line.  LF only.
# WHY THERE IS NO MMQ IN OUR HIP BUILDS (MEASURED from the tree, not guessed): llama.cpp's MMQ prompt kernels (src/prefill/moe_mmq.cu, the vendored
#   third_party/strata-ggml/ggml/src/ggml-cuda mmq-config-rdna3*.cuh, strata_hip_mmq in cmake/backends/hip.cmake) were REMOVED from the tree in upstream 0.2.16 (commit 3e26b4e15, 128 files,
#   -34,510 lines: "no release build compiled MMQ any more"); before that HIP needed -DSTRATA_PREFILL_MMQ=ON (default OFF in every release, v0.2.15 CMakeLists.txt:105) and the commit's own gate says
#   that flag "compiled nothing" on gfx12.  Owner decision on dev: MOD_PLAN.md section 8 row 3 "the llama.cpp MMQ kernels stay OUT" (T-1942); tools/check_no_mmq.py + the ctest no_mmq_symbols /
#   no_ggml_symbols keep them out.  `git revert 3e26b4e15` on dev-v0227 conflicts in 26 files (cmake, packaging, docs, settings register) after 4,599 commits.  MOD_PLAN.md says: MMQ comparison builds
#   come from the tag v0.2.15.  So the build fix delivered here is that comparison build (mqmk), as the ORACLE for the restore decision, plus the own int8 WMMA route (mqmw).
# Stages
#   mqmk      build-mq27-102: tag v0.2.15 on ROCm 10.2, gfx1100, -DSTRATA_PREFILL_MMQ=ON (the release recipe: STRATA_MMQ=OFF) [MQ_MMQ=ON adds -DSTRATA_MMQ=ON]; census gate: MMQ sources must be in
#             build.ninja (rc 6 otherwise: the flag compiled nothing).  Needs a git checkout with the tag v0.2.15 ($MQ_GIT, default $D/wt).  Estimate 20-45 min.  UNVERIFIED recipe (v0.2.15 on ROCm 10.2).
#   mqmw      build-mq27w-102: branch port/v0227-mmq (dev-v0227 + 3 commits) from the PC bundle $D/nb/mq27.bundle + mq27.head (`git bundle create ... ^origin/dev-v0227 port/v0227-mmq`),
#             built with the p102_make.sh recipe exactly like nbmake-pf27-102 (REFCACHE = build-dev27's cache).  Targets include hip_prefill_fused_q36, hip_prefill_expert_paths_bench.
#   mqpar     parity: (1) the microbench probe's --parity (wmma vs dp4a bit-identical, both vs the host double reference), (2) hip_prefill_fused_q36 with STRATA_Q36_FUSED_W11=1 (reference + int8 model).
#   mqbench   (1) the probe's --bench + --tune --table ($D/mq27/mmq_tuning.txt), (2) hip_prefill_expert_paths_bench --shape=q36 (the engine's own int8 / grouped / fused columns, STRATA_Q36_FUSED_W11=1).
#   mqscreen  prints the three runner lines for specs 1950 (W11 screen), 1951 (MMQ oracle, needs mqmk), 1952 (W11 confirm, HELD until 1950 is positive); the runner itself is the queue's.
# Everything runs through the ROCm 10.2 rules: no core-10.0, no env-p24, no hipblaslt-100401.  Last line: MQ_DONE stage=NAME rc=N.   rc 2 refused (inputs), 3 busy / disk floor, 4 purity, 6 census.
set -u
D=${MQ_D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results
MQ=$D/mq27
STAGE=${1:-}
ROC=/opt/rocm/core-10.2
CM=${MQ_CMAKE:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${MQ_NINJA:-/home/dan/clone-of-d/src/Strata/.venv/bin/ninja}
JOBS=${MQ_JOBS:-8}
FLOOR=${MQ_FLOOR_GIB:-25}
say() { echo "[mq27 $STAGE $(date +%T)] $*"; }
finish() { mkdir -p "$R"; echo "$1" > "$R/$STAGE.rc"; echo "MQ_DONE stage=$STAGE rc=$1"; exit "$1"; }
free_gib() { df -P "$D" | awk 'NR==2 {printf "%d", $4/1048576}'; }
busy() { pgrep -f "[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; }
need_floor() { f=$(free_gib); [ "${f:-0}" -ge "$FLOOR" ] || { say "ERROR free disk ${f:-?} GiB below the floor $FLOOR GiB"; finish 3; }; }
rocm_env() { export PATH=$ROC/bin:$PATH LD_LIBRARY_PATH=$ROC/lib ROCM_PATH=$ROC HIP_PATH=$ROC HIP_VISIBLE_DEVICES=0; }
mkdir -p "$MQ" "$R"
[ -d "$ROC/lib" ] && [ -x "$ROC/lib/llvm/bin/clang++" ] || { say "ERROR no ROCm tree $ROC"; finish 2; }
case "$STAGE" in
mqmk)
  need_floor; busy && { say "ERROR box busy"; finish 3; }
  GIT=${MQ_GIT:-$D/wt}
  git -C "$GIT" rev-parse -q --verify "v0.2.15^{commit}" >/dev/null 2>&1 || { say "ERROR no tag v0.2.15 in $GIT (fetch it: git -C $GIT fetch origin tag v0.2.15)"; finish 2; }
  WT=$D/mq15wt
  [ -d "$WT" ] || git -C "$GIT" worktree add -q --detach "$WT" v0.2.15 || { say "ERROR worktree add $WT"; finish 2; }
  git -C "$WT" checkout -q -f --detach v0.2.15 && git -C "$WT" log --oneline -1 | tee "$R/mqmk-head.txt"
  rocm_env
  HIPDIR=$(dirname "$(find "$ROC" -name hip-config.cmake 2>/dev/null | head -1)")
  HLTDIR=$(dirname "$(find "$ROC" -name hipblaslt-config.cmake 2>/dev/null | head -1)")
  [ -f "$HIPDIR/hip-config.cmake" ] || { say "ERROR no hip-config.cmake under $ROC"; finish 2; }
  B=$D/build-mq27-102; mkdir -p "$B"
  say "configure start (tag v0.2.15, MQ_MMQ=${MQ_MMQ:-OFF})"
  # shellcheck disable=SC2086
  $CM -S "$WT" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" "-DCMAKE_HIP_FLAGS_RELEASE=-O3 -DNDEBUG" \
    -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ=${MQ_MMQ:-OFF} -DSTRATA_MMQ_KQUANTS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="$ROC/lib/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROC" -Dhip_DIR="$HIPDIR" ${HLTDIR:+-Dhipblaslt_DIR="$HLTDIR"} > "$B/configure.log" 2>&1 \
    || { tail -20 "$B/configure.log"; say "ERROR configure failed ($B/configure.log): the v0.2.15 recipe is UNVERIFIED on ROCm 10.2; read the log"; finish 1; }
  LEAK=$(grep -n "core-10\.0" "$B/CMakeCache.txt" "$B/build.ninja" 2>/dev/null | head -5)
  [ -z "$LEAK" ] || { echo "$LEAK"; say "ERROR purity gate: core-10.0 in the configuration"; finish 4; }
  NM=$(grep -c -E "moe_mmq\.cu|mmq-instance|mmq_tab_instance" "$B/build.ninja" 2>/dev/null)
  say "census: build.ninja lines naming MMQ sources: $NM"
  echo "mmq_census=$NM" > "$R/mqmk-census.txt"
  [ "${NM:-0}" -gt 0 ] || { say "ERROR census: no MMQ source in the build graph (STRATA_PREFILL_MMQ compiled nothing, as the 0.2.16 removal commit says for gfx12); try MQ_MMQ=ON"; finish 6; }
  say "build start"; T0=$(date +%s)
  nice -n 10 $CM --build "$B" --target strata -j "$JOBS" > "$B/build.log" 2>&1; brc=$?
  say "build rc=$brc in $(( $(date +%s) - T0 )) s"
  [ $brc = 0 ] && [ -x "$B/strata" ] || { grep -E "^FAILED|error:" "$B/build.log" | head -20; finish 1; }
  sha256sum "$B/strata" | tee "$R/mqmk.sha256"
  # proof strings of the binary: the MMQ routes and the dense switch exist in it
  for s in "on MMQ (int8)" "dense MMQ on" "STRATA_Q36_NO_MMQ"; do grep -q -a -F "$s" "$B/strata" && say "proof string present: $s" || { say "ERROR proof string missing in the binary: $s"; finish 6; }; done
  LD_LIBRARY_PATH=$ROC/lib ldd "$B/strata" > "$R/mqmk-ldd.txt" 2>&1
  for lib in libamdhip64 libhipblaslt libhsa-runtime64; do l=$(grep "$lib" "$R/mqmk-ldd.txt" | head -1); [ -n "$l" ] || continue; rp=$(readlink -f "$(echo "$l" | awk '{print $3}')"); case "$rp" in $ROC/*) echo "ldd ok $lib";; *) say "ERROR ldd: $lib -> $rp"; finish 5;; esac; done
  # the flags the oracle spec passes must exist in the v0.2.15 binary
  for f in --native --max-context --mtp; do grep -q -a -F -e "$f" "$B/strata" && say "flag present: $f" || say "WARN flag $f not found in the v0.2.15 binary strings (spec 1951 args may need a change)"; done
  finish 0;;
mqmw)
  need_floor; busy && { say "ERROR box busy"; finish 3; }
  BND=$D/nb/mq27.bundle; HEADF=$D/nb/mq27.head
  [ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND / $HEADF (PC: git bundle create mq27.bundle ^origin/dev-v0227 port/v0227-mmq; git rev-parse port/v0227-mmq > mq27.head; copy both to $D/nb)"; finish 2; }
  cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
  git bundle verify -q "$BND" > "$MQ/bundle.verify" 2>&1 || { say "ERROR bundle does not verify: $(tail -2 "$MQ/bundle.verify" | tr '\n' ' ')"; finish 2; }
  git fetch -q -f "$BND" "refs/heads/port/v0227-mmq:refs/heads/nbmq27" || { say "ERROR bundle fetch"; finish 2; }
  [ "$(git rev-parse nbmq27)" = "$(cat "$HEADF")" ] || { say "ERROR head of nbmq27 is not $(cat "$HEADF")"; finish 2; }
  WT=$D/mq27wt
  [ -d "$WT" ] || git worktree add -q --detach "$WT" nbmq27 || { say "ERROR worktree add"; finish 2; }
  git -C "$WT" checkout -q -f --detach nbmq27; git -C "$WT" log --oneline -1 | tee "$R/mqmw-head.txt"
  grep -q -a -F "STRATA_Q36_FUSED_W11" "$WT/terminal/data/settings-register.json" || { say "ERROR the tree lacks STRATA_Q36_FUSED_W11 (register)"; finish 2; }
  P102=${NB_P102:-$D/p24wt/bench/results/2026-12-02-arch/p102_make.sh}; B10=$D/build-dev27
  [ -f "$P102" ] && [ -f "$B10/CMakeCache.txt" ] || { say "ERROR no $P102 or $B10/CMakeCache.txt"; finish 2; }
  say "build start (10.2, recipe p102_make.sh)"; T0=$(date +%s)
  SRC=$WT B=$D/build-mq27w-102 REFCACHE=$B10/CMakeCache.txt TAG=nbp102-mq27w ALLOW_HEAD_DIFF=1 sh "$P102"; brc=$?
  say "p102_make rc=$brc in $(( $(date +%s) - T0 )) s"
  B=$D/build-mq27w-102
  [ -x "$B/strata" ] || { say "ERROR no $B/strata"; finish 1; }
  grep -q -a -F "STRATA_Q36_FUSED_W11" "$B/strata" || { say "ERROR proof: the binary does not carry STRATA_Q36_FUSED_W11"; finish 6; }
  for t in hip_prefill_fused_q36 hip_prefill_expert_paths_bench; do f=$(find "$B" -maxdepth 3 -name "$t" -type f | head -1); [ -n "$f" ] && say "test target built: $f" || say "WARN target $t missing (stage mqpar / mqbench need it)"; done
  mkdir -p "$B/tuning"; cp "$WT"/terminal/tools/hip/gfx1100-hipblaslt-*.txt "$B/tuning/" 2>/dev/null; ls "$B/tuning"
  finish $brc;;
mqpar|mqbench)
  busy && { say "ERROR box busy"; finish 3; }
  need_floor
  rocm_env
  PB=$D/mq27wt/tools/pancake/probes/mmq_iu8.hip.cpp
  [ -f "$PB" ] || PB=$MQ/mmq_iu8.hip.cpp
  [ -f "$PB" ] || { say "ERROR no probe source (stage mqmw first, or copy mmq_iu8.hip.cpp to $MQ)"; finish 2; }
  "$ROC/bin/hipcc" -O2 --offload-arch=gfx1100 "$PB" -o "$MQ/mmq_iu8" > "$MQ/probe_build.log" 2>&1 || { tail -15 "$MQ/probe_build.log"; say "ERROR probe build"; finish 1; }
  B=$D/build-mq27w-102
  if [ "$STAGE" = mqpar ]; then
    "$MQ/mmq_iu8" --parity > "$R/mqpar-probe.txt" 2>&1; prc=$?; tail -4 "$R/mqpar-probe.txt"; say "probe parity rc=$prc"
    T=$(find "$B" -maxdepth 3 -name hip_prefill_fused_q36 -type f | head -1)
    if [ -n "$T" ]; then STRATA_Q36_FUSED_W11=1 "$T" > "$R/mqpar-fused-q36.txt" 2>&1; qrc=$?; tail -6 "$R/mqpar-fused-q36.txt"; say "hip_prefill_fused_q36 (W11) rc=$qrc"; else qrc=2; say "WARN no hip_prefill_fused_q36 in $B"; fi
    [ $prc = 0 ] && [ $qrc = 0 ] && finish 0 || finish 7
  else
    "$MQ/mmq_iu8" --bench --mode both > "$R/mqbench-probe.txt" 2>&1; say "probe bench rc=$?"
    "$MQ/mmq_iu8" --tune --table "$MQ/mmq_tuning.txt" > "$R/mqbench-tune.txt" 2>&1; say "probe tune rc=$?"; cp "$MQ/mmq_tuning.txt" "$R/mqbench-mmq_tuning.txt" 2>/dev/null
    grep -E "^KILL\?" "$R/mqbench-tune.txt" | tee "$R/mqbench-kill.txt"
    T=$(find "$B" -maxdepth 3 -name hip_prefill_expert_paths_bench -type f | head -1)
    if [ -n "$T" ]; then STRATA_Q36_FUSED_W11=1 "$T" --shape=q36 --tokens=2048,8192,20000 --all > "$R/mqbench-paths-q36.txt" 2>&1; say "paths bench rc=$?"; grep "^RESULT " "$R/mqbench-paths-q36.txt" | head -80
    else say "WARN no hip_prefill_expert_paths_bench in $B"; fi
    finish 0
  fi;;
mqscreen)
  cat <<EOS
Runner lines (the queue's runner; the build name decides the engine):
  spec 1950  W11 screen        needs build-mq27w-102 (mqmw)   arms q36-def / q36-w11    proof: 'STRATA_Q36_FUSED_W11=1: N of M layers on the fused int8 WMMA kernels'
  spec 1951  MMQ oracle        needs build-mq27-102 (mqmk)    arms mmq15 / nommq15 / mmq15-dense   proof: 'prompt experts on MMQ (int8)', 'dense MMQ on (STRATA_DENSE_MMQ=1)'
  spec 1952  W11 confirm       HELD until 1950 screens at or above +10% on long32k (one follow-up test per feature)
Order: mqmw, mqpar, mqbench, [1950], mqmk, [1951]: mqmk is independent (CPU only) and can build while nothing else runs on the GPU.
EOS
  finish 0;;
*) echo "usage: $0 mqmk|mqmw|mqpar|mqbench|mqscreen"; exit 2;;
esac
