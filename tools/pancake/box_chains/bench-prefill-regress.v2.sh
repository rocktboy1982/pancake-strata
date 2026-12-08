#!/bin/sh
# bench-prefill-regress.v2.sh - v2 of the v1 chain, written 2026-11-29 (T-1220; owner order: stock v0.2.12 against the fork as it ran on engine 0.1.58, same box, prefill only).
# CHANGES AGAINST v1 (everything else is v1 unchanged): (1) NEW ARM stock-0212 = upstream v0.2.12 (tag commit 146df3c46, engine 0.1.58), built here from the source the fork's
#   old main contains (the fork's merge-base with v0.2.12 is the tag itself); (2) BOTH old trees are built with -DSTRATA_PREFILL_MMQ=ON (v1 left MMQ OFF unless OLD_MMQ=1; the
#   0.2.12 release, packaging/build_hip_linux.sh and tools/hip/build_windows.bat all build MMQ ON, so v1's old-default arm would not have been the reporter's 0.1.58); OLD_MMQ=0
#   gives the v1 build; (3) prefill_regress.py prints "fork-0158 against stock-0212" (1.000 = identical; the code read says the fork is v0.2.12 for prompt reading unless a switch is set, T-1220).
#   The table's regression verdict (exit 10 / 11) is unchanged: new-default / new-plain against old-default.  NOT RUN: written, sh -n and BL_DRY=1 only.
# (4) THE hipBLASLt TABLE (suspect S1 of T-1170) IS MADE VISIBLE: the 0.1.58 engine reads <engine folder>/tuning/<arch>-hipblaslt-<version>.txt by itself on ANY card (gemm.cu
#   own_tuning_dir), but a plain build folder has no tuning/ (the packages get it from packaging/stage_tuning.py), so without this step the old-default and stock-0212 arms would
#   run plain hipBLAS and the box could never show S1.  v2 copies tools/hip/gfx1100-hipblaslt-$HLTVER.txt beside both old binaries (HLTVER = the version of the box's ROCm
#   hipBLASLt header, else 100401) and adds two isolation arms (BL_TABLE_ARMS=0 drops them): stock-0212-notable (same binary, STRATA_HIPBLASLT_TABLE=off) and stock-0216-table
#   (stock v0.2.16 with STRATA_HIPBLASLT_TUNING=<that table>).  Reading: stock-0212 >> stock-0216 and stock-0212-notable ~ stock-0216 and stock-0216-table ~ stock-0212 = S1.
#   Time: 2 more arms x 3 cases x 3 reps, about +40 min (about 2.7 h in all); BENCH_BUDGET_S default raised to 16000.
# (v1 header follows) bench-prefill-regress.v1.sh - does the prefill regression an RX 9060 XT user reported (engine 0.1.58 -> 0.1.62, "prefill max" 1,702.6 -> 1,393.9 tok/s, -18%) show on OUR card?
# Owner order 2026-11-27 22:55 ("yes we need to test and identify that"); TEST_LEDGER.md T-1170, MOD_PLAN.md section 9.  The box (gfx1100, 5950X, PCIe 4.0) runs it
# idle-only AFTER the lead batch's build phase.  WRITTEN AND DRY-RUN ONLY on 2026-11-27 (sh -n, BL_DRY=1); never run before the owner lets the box go.
#
# WHAT IT COMPARES (same card, same model, same plain-upstream config as base):
#   old-default   OLD pancake main origin/main-backup-2026-11-20 (eec0c0896, engine 0.1.58), built here (step 1), no flags     = the reporter's "0.1.58"
#   new-default   NEW fork main = updated-strata build ($PM/benchus/build-us/strata, the binary of the final race T-1030), plus the five flags the
#                 normal start adds on gfx1100 (terminal/data/tuned-flags.json: hipBLASLt 100401 table, RDNA_Q6K, GR_RDNA, RDNA_MMVQ_WAVE=3, --pcie-frac 0)
#   new-plain     the same binary with STRATA_TUNED_FLAGS=0 (plain upstream behaviour; abtest starts the exe directly, so this is also "no preset")
#   new-updated   the same binary with the `updated` preset of spec 220 (54 env + 14 args beyond the release preset)
#   stock-0216    $PM/benchus/build-up/strata (stock upstream v0.2.16) when it exists
# METRIC: `prompt_tps`, the prompt speed of the engine's own log line for ONE cold prompt (abtest cases long10k / long32k / long64k = 10K / 32K / 64K tokens, the unique
#   first line keeps every read cold).  It is NOT the Monitor card's "prefill max" (serve/web/app.js speedRange: the fastest of the newest 500 requests of ANY size,
#   (prompt_tokens - reused) / prompt_ms; the card exists only since v0.2.16, commit 4fe921325 of 2026-11-17, so the reporter's 0.1.58 number came from something else,
#   which is why the reporter is asked for the exact line).  A cold read of 32K tokens is the closest fixed-size equivalent.
# PROTOCOL: abtest confirm tier, 3 reps A B B A (--block 3 --warmup 1 --outlier robust --reclaim-max 3 --no-early-stop), regime canary on every start (--regime-all),
#   ABTEST_SETTLE_AFTER_LONG_S=120 as in the final race.  Pass 2 (per-stage lines): one long32k read per arm with STRATA_PREFILL_TIMING=1 ("strata prefill timing:" lines
#   of the engine logs: hc read, gdn, qsa, gemm gate/up, gemm down, host grouping, ... , host staging).  Table, ratios and the verdict: prefill_regress.py.
# DECISION RULE (prefill_regress.py table): new/old ratio < 0.92 on any size for new-default or new-plain, OR one per-stage time grew > 15% (stages over 2% of the old timeline)
#   -> prints  REGRESSION PRESENT ON GFX1100: run the bisect   and the bisect recipe (below);
#   otherwise prints  NOT REPRODUCED ON GFX1100: the cause is likely gfx1200-specific (gfx1100-tuned flags or RDNA4 paths): send the reporter the A/B plan.
#   (A gfx1100 result says nothing about gfx1200 either way: an absent regression here does not clear the engine on RDNA4, see T-1170.)
# BISECT RECIPE printed on a regression: git bisect --first-parent over 7be42963e (v0.2.12, engine 0.1.58) .. 64524fb9f (v0.2.16, engine 0.1.62): 418 first-parent commits,
#   303 of them merges, ceil(log2 418) = 9 steps; each step is one configure + build of strata into its own folder (the old-main build time of step 1, measured, is the
#   estimate: BUILD_S below, 3.6 min on a warm ccache-less full build of this box in 2026-11-19, 8-10 min with -j8 and nice) + one long32k read (~3 min with the engine start):
#   about 9 x (build + 3) min = 1.7 - 2 h.  Tool: tools/pancake/prefill_bisect_for_reporter.sh (BENCH_CMD = the generated $T/bisect_bench.sh).  Layout move 4058aa782 (the top level
#   became engine/ ...) is handled by the script; ROCm 10.0 must build every commit (a failed build is a skip, exit 125).
# TIME: builds 10 (old main; the new build and the stock build already exist and are never rebuilt) + smoke 5 + pass 1 (5 arms x 3 reps x (start ~2 + reads ~2 + settle 2)) ~ 75-90
#   + pass 2 (5 starts) ~ 20 -> about 2 h, 2.5 h worst case; BENCH_BUDGET_S (default 12000) bounds it, pass 2 is skipped when under 25 min are left.
# RULES (as bench-final-us.sh): box jobs never overlap (busy() with [c]lang\+\+ ...); pancake.service stopped only after 3 idle minutes without a client and left down for the
#   scheduler; nothing is deleted or overwritten (a second run refuses when its results exist; BL_TAG=<x> makes a new set); /mnt/pancake needs >= 8 GB free for the old build
#   (never deleted to make room: the chain stops); / needs 300 MB.  Result folder /home/dan/auto-runs/benchprefill/<BL_TAG>/, build under /mnt/pancake/benchpf/.
#   Marker: the last line of the log is WINBENCHPFREG_DONE (the line before it is WINBENCHPFREG_ABORTED after an abort).  The file name has no "win-chain", "redo-chain" or
#   "tail-chain": no busy() of another chain sees it, so its own busy() lists theirs.
# DRY RUN: BL_DRY=1 sh bench-prefill-regress.v1.sh   prints every step and command, runs nothing, writes only to stdout.  sh -n checks the syntax.
BL_TAG=${BL_TAG:-r2}; BL_DRY=${BL_DRY:-0}
S=/home/dan/clone-of-d/src; R=$S/Strata-win; L=${BL_LOG:-$S/$(basename "$0" .sh).log}; O=/home/dan/auto-runs/benchprefill/$BL_TAG; T=$O/work
PM=/mnt/pancake/benchpf; USB=/mnt/pancake/benchus; HN=$PM/harness; OLD=$PM/src-old; BOLD=$PM/build-old; ST12=$PM/src-st12; BST12=$PM/build-st12; ST12SHA=146df3c468739147f520ac3816de806f71232571   # tag v0.2.12 (engine 0.1.58), contained in the fork repo
OLDSHA=eec0c08962f761a74e0b9758a2f42e0bcca668b0   # origin/main-backup-2026-11-20 (the old pancake main, engine 0.1.58 per its CMakeLists.txt)
NEWEXE=$USB/build-us/strata; UPEXE=$USB/build-up/strata; USSRC=$USB/src-us
[ "${OLD_MMQ:-1}" = 0 ] && MMQARG= || MMQARG=-DSTRATA_PREFILL_MMQ=ON
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
CM=/home/linuxbrew/.linuxbrew/bin/cmake; ROCM=$STRATA_ROCM_ROOT; NINJA=$S/Strata/.venv/bin/ninja
DATA=/home/dan/clone-of-d/Strata-data; REPO_URL=https://github.com/rocktboy1982/pancake-strata.git
T0=$(date +%s); BUDGET=${BENCH_BUDGET_S:-16000}; POLL=5
export PATH=$ROCM/bin:$R/.venv/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib HIP_VISIBLE_DEVICES=0
HPY=${BENCH_HARNESS_PY:-$R/.venv/bin/python}; export HPY ABTEST_PYTHON=$HPY ABTEST_SETTLE_AFTER_LONG_S=120
say() { if [ "$BL_DRY" = 1 ]; then echo "[dry] $*"; else echo "$*" >> $L; fi; }
x() { if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: $*"; return 0; fi; "$@"; }   # x CMD...: runs it, or only prints it in a dry run
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[c]test|[a]btest.py|[t]ask_gate.py|[r]eplay_turns.py|[q]uality_gate.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[c]onv_trace.py|[a]uto-chain|[a]uto-post|[i]q_avx2_parity|[t]tft_bench.py|[w]in-chain[A-Za-z0-9]*\.sh|[x-z]tail-chain[A-Z]\.sh|[a]fter7|[b]ench-(updated(AA|RD)|diagUS|exact|rdgate|sweep|retest|final-us|hwq|sched|buildonly)[.a-z0-9]*\.sh|[r]un-queue-us[0-9]*\.sh|[r]edo-chainAA\.sh" >/dev/null 2>&1; }
QI=${BENCH_PREIDLED:-0}
wait_idle() { [ "$BL_DRY" = 1 ] && { echo "[dry] wait_idle: 3 clean polls of 60 s (2 of 15 s when scheduled)"; return 0; }
  if [ "$QI" = 1 ]; then q=0; while [ $q -lt 2 ]; do if busy; then q=0; sleep 15; else q=$((q+1)); sleep 15; fi; done; else q=0; while [ $q -lt 3 ]; do if busy; then q=0; sleep 60; else q=$((q+1)); sleep 60; fi; done; QI=1; fi; }
elapsed() { echo $(( $(date +%s) - T0 )); }
left() { echo $(( BUDGET - $(elapsed) )); }
clients() { ss -Htn state established '( sport = :11437 )' 2>/dev/null | wc -l; }
freekb() { df -Pk "$1" 2>/dev/null | awk 'NR==2{print $4}'; }
finish() { say "service stays down (the scheduler decides) $(date +%T); / free $(freekb /) KB, /mnt/pancake free $(freekb /mnt/pancake) KB, box time $(elapsed) s"; [ "$BL_DRY" = 1 ] || echo WINBENCHPFREG_DONE >> $L; }
abort() { say "ERROR $*"; say "WINBENCHPFREG_ABORTED: $*"; finish; exit 1; }
errline() { pat='error|fatal|abort|died|failed|needs|cannot|exception|terminate|no such|not found|unrecognized|unknown'
  a=$(grep -i -m1 -E "$pat" "$1" 2>/dev/null | cut -c1-240); [ -n "$a" ] || a=$(grep -m1 . "$1" 2>/dev/null | cut -c1-240)
  e=; for f in "$2"/*.engine.log "$2"/*.out; do [ -f "$f" ] || continue; e=$(grep -i -E "$pat" "$f" 2>/dev/null | tail -n 1 | cut -c1-240); [ -n "$e" ] && break; done
  echo "first error line of the stdout: [$a]; engine log: [$e]"; }
on_signal() { say "signal received $(date +%T): the chain ends (a running abtest keeps its own watchdog)"; say "WINBENCHPFREG_ABORTED: signal"; finish; exit 1; }
trap on_signal HUP INT TERM
need_disk() { [ "$BL_DRY" = 1 ] && { echo "[dry] need_disk $1: /mnt/pancake >= 8 GB, / >= 300 MB"; return 0; }
  [ "$(freekb /mnt/pancake)" -ge 8388608 ] || abort "$1: /mnt/pancake has $(freekb /mnt/pancake) KB free (< 8 GB); nothing was deleted"
  [ "$(freekb /)" -ge 307200 ] || abort "$1: / has $(freekb /) KB free (< 300 MB)"; }
ab() {  # ab NAME LIMIT SPEC flags...: one abtest run from the synced harness, its own session under timeout
  nm=$1; lim=$2; sp=$3; shift 3
  say "START $nm $(date +%F_%T) (limit $lim s, budget left $(left) s)"
  if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: cd $HN && setsid timeout -k 100 $lim $HPY tools/pancake/abtest.py $sp $* --out $O/$nm.jsonl > $O/$nm.stdout"; return 0; fi
  ( cd $HN && setsid timeout -k 100 $lim "$HPY" tools/pancake/abtest.py "$sp" "$@" --out $O/$nm.jsonl > $O/$nm.stdout 2>&1 ); rc=$?
  say "END $nm exit=$rc $(date +%T)"
  [ $rc -eq 0 ] || say "ERROR $nm exit=$rc: $(errline $O/$nm.stdout $O/$nm) (the rows that were measured stand)"
  grep -E "ORDER EFFECT|DRIFT|SETTLE|REGIME" $O/$nm.stdout 2>/dev/null | cut -c1-220 >> $L
  return $rc; }
PY() { x "$HPY" $HN/tools/pancake/box_chains/prefill_regress.py "$@"; }

# ------------------------------------------------------------------ 0. refuse a second run, service down, idle, prerequisites
if [ "$BL_DRY" != 1 ]; then
  mkdir -p $O $T $PM || abort "cannot create $O / $PM"; echo "START $(date +%F_%T) prefill regression check ($BL_TAG)" >> $L
  for f in $O/prefill-main.jsonl $O/prefill-timing.jsonl; do [ -e "$f" ] && abort "this set ($BL_TAG) was run before ($f exists): nothing is overwritten (BL_TAG=<new> for another)"; done
else echo "[dry] START prefill regression check ($BL_TAG); log would be $L; results $O; build $BOLD"; fi
if [ "$BL_DRY" = 1 ]; then echo "[dry] stop pancake.service after 3 idle minutes without a client on :11437 (never start it again here)"
elif systemctl --user is-active --quiet pancake.service; then
  q=0; while [ $q -lt 3 ]; do if [ "$(clients)" -gt 0 ]; then q=0; say "WAIT service has clients $(date +%T)"; else q=$((q+1)); fi; sleep 60; done
  systemctl --user stop pancake.service; say "service stopped (idle) $(date +%T)"
else say "service already stopped"; fi
wait_idle; need_disk START
if [ "$BL_DRY" != 1 ]; then
  miss=; for f in $ROCM/bin/rocminfo $ROCM/bin/hipcc $ROCM/lib/llvm/bin/clang++ $CM $NINJA $NEWEXE $USSRC/terminal/data/tuned-flags.json $HPY \
                  $DATA/packs/iq2_xs/tokenizer $DATA/mtp/rt $DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf; do [ -e "$f" ] || miss="$miss $f"; done
  [ -z "$miss" ] || abort "PREREQ missing:$miss (the new build under $USB is the one of the final race: this chain never rebuilds it)"
  rocminfo 2>/dev/null | grep -q -E "Name: +gfx1100" || abort "PREREQ rocminfo lists no gfx1100 device (HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES)"
  say "PREREQ ok $(date +%T); new binary $NEWEXE ($(stat -c %s $NEWEXE) bytes), stock binary $([ -x $UPEXE ] && echo present || echo absent)"
else echo "[dry] PREREQ: ROCm tools, cmake, ninja, $NEWEXE, tuned-flags.json, model + pack + mtp files, rocminfo shows gfx1100"; fi
[ -x $UPEXE ] || UPARG=-; [ -x $UPEXE ] && UPARG=$UPEXE; [ "$BL_DRY" = 1 ] && UPARG=$UPEXE

# ------------------------------------------------------------------ 1. harness (pinned by SWEEP_HARNESS_SHA) and the OLD main source, mtimes reset (tar xmf)
SHA=${SWEEP_HARNESS_SHA:-$(timeout 60 git ls-remote $REPO_URL refs/heads/port/rdna3-decode 2>/dev/null | cut -f1)}
if [ "$BL_DRY" = 1 ]; then echo "[dry] SYNC harness: curl codeload tar.gz/\$SHA -> tar xzmf --strip-components=1 -C $HN (needs this file's helper prefill_regress.py, abtest.py, spec 220)"
  echo "[dry] SYNC old main: curl codeload tar.gz/$OLDSHA -> tar xzmf --strip-components=1 -C $OLD"
else
  HARN=$PM/harness.tgz; rm -f $HARN.part
  if [ -n "$SHA" ] && timeout 1200 curl -sfL -o $HARN.part https://codeload.github.com/rocktboy1982/pancake-strata/tar.gz/$SHA && tar tzf $HARN.part >/dev/null 2>&1; then mv $HARN.part $HARN; say "SYNC harness: port/rdna3-decode $SHA"
  else abort "SYNC harness download failed"; fi
  mkdir -p $HN && tar xzmf $HARN --no-same-owner --strip-components=1 -C $HN || abort "SYNC harness tar failed"
  for need in tools/pancake/abtest.py tools/pancake/box_chains/prefill_regress.py bench/specs/220-updated-vs-upstream-short.json configs/pancake/flashnext-iq2_xs-plain-upstream.json; do
    [ -f "$HN/$need" ] || abort "SYNC: $need is missing in the synced harness (push this change first)"; done
  need_disk SYNC; OT=$PM/src-old.tgz; rm -f $OT.part; mkdir -p $OLD
  timeout 1800 curl -sfL -o $OT.part https://codeload.github.com/rocktboy1982/pancake-strata/tar.gz/$OLDSHA && tar tzf $OT.part >/dev/null 2>&1 || abort "download of the old main $OLDSHA failed"
  mv $OT.part $OT; tar xzmf $OT --no-same-owner --strip-components=1 -C $OLD || abort "tar of the old main failed"
  grep -q 'VERSION 0.1.58' $OLD/CMakeLists.txt || abort "the old main source does not say engine 0.1.58 ($(grep -m1 'project(strata' $OLD/CMakeLists.txt))"
  say "SYNC old main $OLDSHA: $(grep -m1 'project(strata' $OLD/CMakeLists.txt)"
fi

# ------------------------------------------------------------------ 2. build the OLD main (flat layout, the documented HIP configure; OLD_MMQ=1 adds the 0.2.12 release's -DSTRATA_PREFILL_MMQ=ON)
need_disk BUILD; wait_idle; BS=$(date +%s)
say "BUILD old main $(date +%T) into $BOLD (new folder; an existing binary is kept as bak/strata-old.prev, never deleted)"
if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: $CM -S $OLD -B $BOLD -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM \$MMQARG"
  echo "[dry] RUN: nice -n 10 $CM --build $BOLD -j8 --target strata   (expected 4-10 min)"
else
  mkdir -p $PM/bak $BOLD; [ -x $BOLD/strata ] && { cp -p $BOLD/strata $PM/bak/strata-old.prev; say "BUILD backup strata-old.prev"; }
  $CM -S $OLD -B $BOLD -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM $MMQARG > $BOLD/configure.log 2>&1; rc=$?
  [ $rc -eq 0 ] || { grep -m8 -E "error|CMake Error" $BOLD/configure.log >> $L; abort "old main configure exit=$rc (log $BOLD/configure.log)"; }
  nice -n 10 $CM --build $BOLD -j8 --target strata > $BOLD/build.log 2>&1; rc=$?
  say "BUILD_END old main exit=$rc $(date +%T) (/mnt/pancake free $(freekb /mnt/pancake) KB)"
  [ $rc -eq 0 ] || { grep -m40 -E "error|undefined|CMake Error|FAILED" $BOLD/build.log >> $L; [ -f $PM/bak/strata-old.prev ] && cp -p $PM/bak/strata-old.prev $BOLD/strata
    abort "old main build exit=$rc (log $BOLD/build.log); the HIP code of this tree was built here only by the pancake line (ROCm 10.0 may need the line's own flags: see its docs)"; }
  [ -x $BOLD/strata ] || abort "old main build exit=0 but $BOLD/strata is missing"
fi
BUILD_S=$(( $(date +%s) - BS )); say "BUILD_S=$BUILD_S (the bisect step estimate: one configure + build)"

# ------------------------------------------------------------------ 2b. v2: stock upstream v0.2.12 (tag commit $ST12SHA), same configure and build as the old main above
need_disk BUILD12; wait_idle; BS12=$(date +%s)
say "BUILD stock v0.2.12 $(date +%T) into $BST12 (MMQ arg: ${MMQARG:-none})"
if [ "$BL_DRY" = 1 ]; then echo "[dry] SYNC st12: curl codeload tar.gz/$ST12SHA -> tar xzmf --strip-components=1 -C $ST12; grep 'VERSION 0.1.58' CMakeLists.txt"
  echo "[dry] RUN: $CM -S $ST12 -B $BST12 -G Ninja ... -DCMAKE_HIP_ARCHITECTURES=gfx1100 $MMQARG ; nice -n 10 $CM --build $BST12 -j8 --target strata"
else
  mkdir -p $ST12 $BST12 $PM/bak; T12=$PM/src-st12.tgz; rm -f $T12.part
  timeout 1800 curl -sfL -o $T12.part https://codeload.github.com/rocktboy1982/pancake-strata/tar.gz/$ST12SHA && tar tzf $T12.part >/dev/null 2>&1 || abort "download of stock v0.2.12 $ST12SHA failed"
  mv $T12.part $T12; tar xzmf $T12 --no-same-owner --strip-components=1 -C $ST12 || abort "tar of stock v0.2.12 failed"
  grep -q 'VERSION 0.1.58' $ST12/CMakeLists.txt || abort "the v0.2.12 source does not say engine 0.1.58"
  [ -x $BST12/strata ] && { cp -p $BST12/strata $PM/bak/strata-st12.prev; say "BUILD backup strata-st12.prev"; }
  $CM -S $ST12 -B $BST12 -G Ninja -DCMAKE_MAKE_PROGRAM=$NINJA -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM $MMQARG > $BST12/configure.log 2>&1; rc=$?
  [ $rc -eq 0 ] || { grep -m8 -E "error|CMake Error" $BST12/configure.log >> $L; abort "stock v0.2.12 configure exit=$rc (log $BST12/configure.log)"; }
  nice -n 10 $CM --build $BST12 -j8 --target strata > $BST12/build.log 2>&1; rc=$?
  say "BUILD_END stock v0.2.12 exit=$rc $(date +%T) (/mnt/pancake free $(freekb /mnt/pancake) KB)"
  [ $rc -eq 0 ] || { grep -m40 -E "error|undefined|CMake Error|FAILED" $BST12/build.log >> $L; abort "stock v0.2.12 build exit=$rc (log $BST12/build.log)"; }
  [ -x $BST12/strata ] || abort "stock v0.2.12 build exit=0 but $BST12/strata is missing"
fi
say "BUILD_S12=$(( $(date +%s) - BS12 ))"

# the table beside both old binaries (the engine looks for tuning/ next to its own executable)
HLTH=$ROCM/include/hipblaslt/hipblaslt-version.h
HLTVER=${HLTVER:-$(awk '/HIPBLASLT_VERSION_MAJOR/{a=$3} /HIPBLASLT_VERSION_MINOR/{b=$3} /HIPBLASLT_VERSION_PATCH/{c=$3} END{if (a != "") printf "%d%02d%02d", a, b, c}' $HLTH 2>/dev/null)}; HLTVER=${HLTVER:-100401}
TABLE=$OLD/tools/hip/gfx1100-hipblaslt-$HLTVER.txt
if [ "$BL_DRY" = 1 ]; then echo "[dry] TABLE: hipBLASLt version $HLTVER (header $HLTH); copy $TABLE to $BOLD/tuning/ and $BST12/tuning/ (the engine finds tuning/ beside its executable)"
elif [ -f "$TABLE" ]; then mkdir -p $BOLD/tuning $BST12/tuning && cp -p $TABLE $BOLD/tuning/ && cp -p $TABLE $BST12/tuning/ && say "TABLE $TABLE copied beside both old binaries (hipBLASLt $HLTVER)"
else say "WARN no table $TABLE (hipBLASLt $HLTVER): old-default and stock-0212 run plain hipBLAS, S1 cannot show; the isolation arms are dropped"; TABLE=-; fi
[ "${BL_TABLE_ARMS:-1}" = 0 ] && TABLE=-

# ------------------------------------------------------------------ 3. specs, smoke (one engine start + one 10K read per arm family), pass 1 (table), pass 2 (per-stage timing)
BASE=configs/pancake/flashnext-iq2_xs-plain-upstream.json; SP=$HN/bench/specs/220-updated-vs-upstream-short.json
PY spec --old $BOLD/strata --st12 $BST12/strata --table ${TABLE:--} --new $NEWEXE --up $UPARG --us-src $USSRC --spec220 $SP --base $BASE --out $O/prefill-main.json || abort "spec writer failed"
PY spec --old $BOLD/strata --st12 $BST12/strata --table ${TABLE:--} --new $NEWEXE --up $UPARG --us-src $USSRC --spec220 $SP --base $BASE --out $O/prefill-timing.json --timing || abort "spec writer (timing) failed"
CONF="--tier confirm --block 3 --warmup 1 --outlier robust --reclaim-max 3 --reps 3 --no-early-stop --regime-all"
wait_idle
if [ "$BL_DRY" = 1 ]; then echo "[dry] SMOKE: abtest --tier screen on a copy of the spec (arms old-default and new-plain, case long10k, 1 start each, limit 900 s): the old engine must accept the plain-upstream config's arguments; a failure stops with the engine's error line"
else
  python3 -c 'import json,sys; s=json.load(open(sys.argv[1])); s["arms"]={k:v for k,v in s["arms"].items() if k in ("old-default","new-plain")}; s["cases"]=["long10k"]; s["reps"]=1; json.dump(s,open(sys.argv[2],"w"),indent=1)' $O/prefill-main.json $O/smoke.json
  ab smoke 1800 $O/smoke.json --tier screen --retries 0 || abort "smoke failed: $(errline $O/smoke.stdout $O/smoke)"
  grep -q '"prompt_tps"' $O/smoke.jsonl 2>/dev/null || abort "smoke wrote no prompt row: $(errline $O/smoke.stdout $O/smoke)"
  say "SMOKE ok"
fi
wait_idle; ab prefill-main 14400 $O/prefill-main.json $CONF; rc1=$?
if [ "$BL_DRY" != 1 ] && [ $(left) -lt 1500 ]; then say "pass 2 (per-stage timing) skipped: $(left) s of the budget left"; SKIP2=1; fi
if [ "${SKIP2:-0}" != 1 ]; then wait_idle; ab prefill-timing 7200 $O/prefill-timing.json --tier confirm --reps 1 --no-early-stop --regime-all; fi

# ------------------------------------------------------------------ 4. table and verdict
if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: $HPY prefill_regress.py table --jsonl $O/prefill-main.jsonl --timing-dir $O/prefill-timing > $O/table.txt; verdict exit 10 = regression, 11 = not reproduced"; V=11
else $HPY $HN/tools/pancake/box_chains/prefill_regress.py table --jsonl $O/prefill-main.jsonl --timing-dir $O/prefill-timing > $O/table.txt 2>&1; V=$?; cat $O/table.txt >> $L; fi
if [ "$V" = 10 ] || [ "$BL_DRY" = 1 ]; then
  [ "$BL_DRY" = 1 ] && echo "[dry] (verdict 10 would write the bisect bench and print the recipe:)"
  say "BISECT RECIPE (about 9 steps; BUILD_S=$BUILD_S s per build + ~3 min per read -> about $(( 9 * (BUILD_S + 180) / 60 )) min):"
  say "  git -C <clone> worktree add $PM/bisect-wt 7be42963e   (the good end, engine 0.1.58)"
  say "  cd $PM/bisect-wt && git bisect start --first-parent 64524fb9f 7be42963e"
  say "  BENCH_CMD=$T/bisect_bench.sh THRESHOLD=<middle of the two ends> GFX=gfx1100 ROCM=$ROCM BISECT_OUT=$PM/bisect-builds sh $HN/tools/pancake/prefill_bisect_for_reporter.sh --check   # on the first commit"
  say "  ... the same with 'git bisect run sh $HN/tools/pancake/prefill_bisect_for_reporter.sh'; git bisect log > $O/bisect.log; git bisect reset"
  if [ "$BL_DRY" != 1 ]; then
    cat > $T/bisect_bench.sh <<BEOF
#!/bin/sh
# BENCH_CMD of the bisect: one cold long32k read of the engine \$STRATA_EXE (abtest screen tier, plain config, one arm); prints the prompt tok/s.
d=\$(mktemp -d $T/bb.XXXXXX); python3 -c 'import json,sys; json.dump({"base":sys.argv[1],"lossy":True,"prefill":True,"cases":["long32k"],"reps":1,"arms":{"x":{"exe":sys.argv[2]}}},open(sys.argv[3],"w"))' $BASE "\$STRATA_EXE" \$d/s.json
( cd $HN && timeout 1800 $HPY tools/pancake/abtest.py \$d/s.json --tier screen --retries 1 --out \$d/o.jsonl > \$d/o.stdout 2>&1 ) || exit 1
python3 -c 'import json,sys
v=[r["prompt_tps"] for l in open(sys.argv[1]) for r in json.loads(l)["rows"] if r["case"]=="long32k"]
print(v[-1])' \$d/o.jsonl
BEOF
    say "bisect bench written: $T/bisect_bench.sh"
  fi
fi
[ "$V" = 11 ] && say "result: NOT REPRODUCED ON GFX1100: the cause is likely gfx1200-specific (gfx1100-tuned flags or RDNA4 paths): send the reporter the A/B plan"
[ "$V" = 10 ] && say "result: REGRESSION PRESENT ON GFX1100: run the bisect (recipe above)"
[ "$V" = 2 ] && say "ERROR no usable prompt rows: see $O/prefill-main.stdout"
finish
