#!/bin/sh
# bench-batch-leads.v2.sh - THE BOX BATCH TEST of the lead branches merged on integration/leads-v2 (owner order 2026-11-27: integration v2, built for the CHANGED BOX).  NOT RUN: written
# on the Windows PC while the quality gate held the box; the next agent starts it after the gate.  v2 = bench-batch-leads.v2.sh adapted to: Ryzen 9 5950X, RX 7900 XT at PCIe 4.0 x16,
# ROCm 10.0 ONLY (/opt/rocm/core-10.0; the 10.2 install is pending and needs the owner), /mnt/pancake = a symlink to /home/dan/clone-of-d/pancake-box on an NTFS drive (builds there are
# allowed; free space and exec bit are checked, every path is resolved with readlink -f first).  Every lead switch is default OFF.
# ORDER (by priority): 1 sync + build + ctest -L cpu + GPU parity (rdna_mmvq_parity rdna_gr_parity verify_ecap_test s2_expert_grouped_parity qsa_kv_prefetch_parity spec_block_verify_parity
#   hip_gdn_chunked_ck rdna_chains_parity qsa_shared_scan_parity(+_on) sampler_f32_parity); P P-REGRESS: the prefill-regression check (owner order: a user reports prefill 1702 -> 1394 t/s between
#   engine 0.1.58 and 0.1.62 on an RX 9060 XT) = tools/pancake/box_chains/bench-prefill-regress.v1.sh when that file exists in the tree (about 2 h, higher priority than every lead A/B; its
#   builds are not measurements, its measured part runs alone); 2 compile-only (kres-t9 with the ISA audit, hipflags probe); 3 read-only probes (gpu_snapshot, valu_rate + wmma_rate) and the
#   kernel-level gates (qsa_shared_scan_parity --bench = L3 + O8); 4 the A/B specs by expected gain on THIS box, each screen run 1 then rescreen run 2 of the HIGH arms (AGENTS.md flag testing
#   protocol); 5 profiling (needs PROF_CMD); 6 TAIL (only inside the time budget): the remaining specs, ctest -L gpu, retained replay.
# BELOW THE CUT (owner 2026-11-27, estimates under 0.5% are not worth a spec now; LEADS.md Part W): S10 (+0.4% at most: host rule, not wired, no spec), U7 (< 0.5%) and U8 (<= 0.3%) get their kernel-level
#   parity / gates only (u7-u8-kernel-gate.v1.sh in the tail); their engine A/B specs 264 / 275 run only with BL_RUN_264=1 / BL_RUN_275=1 (set them after the kernel microbench shows >= 5 % / >= 10 %).
#   L3 + O8 (lead/L3-O8, kernel qsa_shared_scan, bit-exact on sm_75 but 17-50 % slower there): its box microbench gates it; specs 294 / 295 run only with BL_RUN_294=1 (shared >= 5 % faster than the default kernel on gfx1100).
# TIME BUDGET: BL_BUDGET_S (default 28800 = 8 h of box time).  Every step has an estimate (BL_DRY=1 prints them with the running total and the CUT LINE); before a spec the script
#   adds the elapsed time to the estimate and SKIPS the spec with a CUT line when it would end after the budget (a cheaper later spec may still fit).  Estimates are guesses
#   from TEST_LEDGER.md T-1027 (a screen start about 5 min short/edit, 6.5 min with long3k/long10k, 9.5 min with 32K/64K, base starts included) and a 10 min full build on the
#   5950X (T-1170: 3.6 min warm, 8-10 min with -j8 and nice; BL_EST_BUILD_MIN).
# ROCm-10.2-ONLY items are skipped with a SKIP line (spec 270, T7 decode copy batch / STRATA_PF_COPY_BATCH re-run: needs HIP 7.17 / ROCm 10.2, owner install pending).  Specs 253 / 254 (S1 hardware
#   queues) are NOT run: the port measured S1 on this box (TEST_LEDGER.md T-1028, specs 290 / 291).  Spec 276 (ablation ladder, 8 h build) and 261 (T8 extra flags, unverified flag names) are not in the batch.
# RULES (all enforced below): IDLE ONLY - it REFUSES (exit 3, one log line) while any busy-pattern process runs, and it does not wait for one (start it by hand when the
#   flag screen / queue is done); it writes only into NEW directories ($ROOT under /mnt/pancake, $OUT under /home/dan/auto-runs; an existing one stops it); it NEVER deletes,
#   moves or edits anything of the queue, the frozen queue files (sweep_candidates.json, us-triage*, retest_groups.json) or an older build; it never kills a foreign process;
#   a failed BUILD stops the chain with ERROR (nothing after it can run); every other step logs START / END rc and the chain CONTINUES after a failed step; the last
#   line of $OUT/batch.log is BATCHLEADS_DONE (also after an abort: the line before is BATCHLEADS_ABORTED <why>).  No sudo anywhere.
#
#   sh tools/pancake/box_chains/bench-batch-leads.v2.sh                      all phases
#   BL_PHASES="1 2" sh ...                                                   only phases 1 and 2 (1 build+tests, 2 compile-only, 3 probes, 4 A/B specs, 5 profiling)
#   BL_DRY=1 sh ...                                                          print the plan (phases, steps, spec order) and exit: nothing is built, no pgrep, no service touched
#   BL_ONLY_SPECS="258 282" sh ...                                           phase 4 restricted to these spec numbers (the order below is kept)
#   BL_REF=integration/leads-v2  BL_BUDGET_S=28800  BL_STOP_SERVICE=1 (stop pancake.service after 3 min without a client; restart it at the end only if this script stopped it)
#   BL_CMAKE_REF=/home/dan/clone-of-d/src/build-win   the build whose CMakeCache.txt supplies the compiler and STRATA_* options (default as shown)
#
# THE LINK IS PCIe 4.0 x16 NOW (owner 2026-11-26; AGENTS.md hardware bullet): the earlier lead batch notes said Gen3; every verdict of THIS run is Gen4 on the 5950X. Do not compare absolute
# tok/s with 5700G rows (TEST_LEDGER.md T-1027). gpu_snapshot.py (phase 3) records the link state before and after; read it with every number.
#
# OWNER ACTIONS (the script never does these; each is marked in the log with a NEEDS-OWNER line when its step cannot run without it):
#   root: ROCm 10.2 install (/opt/rocm/core-10.2; spec 270 arms and the 10.2 hipBLASLt table step: skipped in v2), power profile COMPUTE (pp_power_profile_mode index 5, LEADS.md T14),
#   debugfs hqds (S2 pipe layout needs root: `cat /sys/kernel/debug/kfd/hqds` as root; without it the STARTQUEUE lines say shared=NA), stopping pancake.service (or BL_STOP_SERVICE=1).
#   Not root: the verdicts (decisions go to MOD_PLAN.md sections 3-5, numbers to TEST_LEDGER.md rows, never a new document).
S=${BL_S:-/home/dan/clone-of-d/src}
TS=$(date +%Y%m%d_%H%M%S)
# /mnt/pancake is a SYMLINK to /home/dan/clone-of-d/pancake-box (NTFS): use the resolved path everywhere so cmake / ninja / tar never see the link
PANCAKE_REAL=$(readlink -f /mnt/pancake 2>/dev/null); [ -n "$PANCAKE_REAL" ] || PANCAKE_REAL=/mnt/pancake
ROOT=${BL_ROOT:-$PANCAKE_REAL/batchleads-$TS}
OUT=${BL_OUT:-/home/dan/auto-runs/batchleads-$TS}
L=$OUT/batch.log
REF=${BL_REF:-integration/leads-v2}
REPO_URL=${BL_REPO_URL:-https://github.com/rocktboy1982/pancake-strata.git}
ROCM=${BL_ROCM:-/opt/rocm/core-10.0}
CM=${BL_CMAKE:-/home/linuxbrew/.linuxbrew/bin/cmake}
NINJA=${BL_NINJA:-}
if [ -z "$NINJA" ]; then for c in $S/Strata-win/.venv/bin/ninja $S/Strata/.venv/bin/ninja "$(command -v ninja 2>/dev/null)"; do [ -x "$c" ] && { NINJA=$c; break; }; done; fi
CTEST=${BL_CTEST:-/home/linuxbrew/.linuxbrew/bin/ctest}
HPY=${BL_HARNESS_PY:-$S/Strata-win/.venv/bin/python}; [ -x "$HPY" ] || HPY=python3     # the harness python of AGENTS.md (ABTEST_PYTHON)
BUDGET=${BL_BUDGET_S:-28800}                                                           # 8 h of box time
EST_BUILD=${BL_EST_BUILD_MIN:-10}                                                      # minutes of one full HIP build on the 5950X (T-1170: a full HIP build of this box took 3.6 min warm, 8-10 min with -j8 and nice)
CMAKE_REF=${BL_CMAKE_REF:-/home/dan/clone-of-d/src/build-win}
DATA=/home/dan/clone-of-d/Strata-data
PHASES=${BL_PHASES:-"1 P 2 3 4 5 6"}
SRC=$ROOT/src                     # the synced tree of $REF (tar xmf: mtimes reset)
BUILD=$SRC/build-hip              # default flags: the conventional name tools/pancake/test_phase.sh and the presets expect
KVPF=$ROOT/build-kvpf             # -DSTRATA_ATTN_KV_PREFETCH=ON (spec 275)
HF_ROOT=$ROOT/hipflags            # hipflags-build.v1.sh builds (specs 260 / 261)
ABL=$ROOT/ablate-f16              # bench-ablate-f16.sh (spec 276)
LIM_SCREEN=${BL_LIM_SCREEN:-5400}; LIM_RESCREEN=${BL_LIM_RESCREEN:-5400}
HIGH_BAR=${BL_HIGH_BAR:-2.0}      # flag testing protocol (owner, 2026-11-20): a case >= 2 % in run 1 (any case) earns run 2; the verdict needs two runs
T0=$(date +%s)

# ------------------------------------------------------------------ the plan (one place; BL_DRY=1 prints it)
# SPECS = priority order (expected gain on THIS box, owner order 2026-11-27): num:name:gate:estimated minutes (screen run 1 + the expected share of a rescreen run 2; builds of the
# spec are added in code).  GATE = the step whose rc must be 0 before the spec runs ("cpu" = ctest -L cpu of phase 1; a parity name = that GPU test; none = no gate).
# Estimate = (arms + 1 warm-up start (+1 closing base when the spec has no base-late)) x start minutes (short/edit 5, + long3k/long10k 6.5, + 32K/64K 9.5) + 0.5 x a 4-start rescreen.
SPECS="273:decode-order-small:cpu:30 224:q2-prompt-tail-screen:cpu:86 256:pf-no-tail-chunk:cpu:57 271:pcopy-rest-usage:cpu:45 272:swap-budget-residency:cpu:50
225:q5-mtp-kv-fp16-screen:cpu:57 262:q4-swap-grace-count-kept-screen:cpu:76 259:q7-tune-paired-screen:cpu:76 274:mtp-head-host:cpu:52
282:q3-mtp-slots-screen:s2_expert_grouped_parity:67 283:q3-mtp-slots-installs-screen:s2_expert_grouped_parity:67 258:mtp-block-verify:spec_block_verify_parity:30
260:hip-vopd-build-ab:hipflags_build:67
292:sampler-f32:sampler_f32_parity:39 293:router-f32:sampler_f32_parity:39"
# phase 6 (only what still fits the budget, in this order): lossy / low-expected-gain / table-dependent specs
TAIL_SPECS="257:snap-state-f16:cpu:39 255:hipblaslt-heuristic-arms:cpu:76 277:reduce-f32:cpu:39 280:gdn-wmma-prefill:cpu:57 263:census-mapped-switches:none:78
264:verify-gemv-chains:rdna_chains_parity:35 275:attn-kv-prefetch:qsa_kv_prefetch_parity:65 294:verify-shared-scan-screen:qsa_shared_scan_parity:60
296:attn-split-occ-screen:qsa_split_occ_parity:57 298:turn-timing-parse-cache:cpu:40 299:ple-admit-gather:cpu:57"
# specs that need an owner switch after their kernel gate (BELOW THE CUT): the number -> the variable
GATED_SPECS="264 275 294"
SKIPPED="295 (confirm of 294: only after 294 earns it) | S10 (not wired) | 253 254 (S1 measured by the port, T-1028) | 270 (ROCm 10.2 only: T7 decode copy batch needs HIP 7.17) | 261 (T8 extra flags: unverified names, 2 more builds) | 276 (F16 ablation ladder: 8 h build)"
PARITY="rdna_mmvq_parity rdna_gr_parity verify_ecap_test s2_expert_grouped_parity qsa_kv_prefetch_parity spec_block_verify_parity hip_gdn_chunked_ck rdna_chains_parity qsa_shared_scan_parity qsa_shared_scan_parity_on qsa_split_occ_parity qsa_merge_daily_parity_split_occ sampler_f32_parity"
# the fixed steps of phases 1-3 + P (minutes): sync 3, configure 3, build $EST_BUILD, parity build 8, ctest cpu 8, parity tests 21, sampler_f32 5, kvpf configure + parity build + run 12, P-REGRESS 120 (BL_EST_PREGRESS_MIN: about 2 h, 2.5 h worst case, T-1170), kres_t9 30, hipflags_probe 2, probes 7, kernel gates (shared scan bench, u7-u8) 15
EST_PREG=${BL_EST_PREGRESS_MIN:-120}
FIXED_MIN=$((3 + 3 + EST_BUILD + 8 + 8 + 21 + 5 + 12 + EST_PREG + 30 + 2 + 7 + 15))
spec_extra() { case $1 in 260) echo $((2 * EST_BUILD));; 275) echo 5;; *) echo 0;; esac; }     # the builds a spec adds (default + vopd-off; the strata binary of build-kvpf)
if [ -n "${BL_DRY:-}" ]; then
  echo "PLAN v2 root=$ROOT out=$OUT ref=$REF phases='$PHASES' budget=$((BUDGET / 60)) min  (5950X, PCIe 4.0 x16, ROCm 10.0 at $ROCM; /mnt/pancake -> $PANCAKE_REAL)"
  echo "PHASE 1 [$FIXED_MIN min incl. phases 2-3] sync $REF; free-space / NTFS exec-bit check; configure + build (default flags) $BUILD (~${EST_BUILD} min); ctest -L cpu (~8); GPU parity: $PARITY (qsa_kv_prefetch_parity in build-kvpf, ~12; sampler_f32_parity hipcc'd by hand)"
  echo "PHASE P P-REGRESS (~${EST_PREG} min): tools/pancake/box_chains/bench-prefill-regress.v1.sh if it exists in the synced tree (sh -n first), else a SKIP line"
  echo "PHASE 2 compile-only: kres-t9.sh (kernel resources + ISA audit, ~30), hipflags-probe.v1.sh (~2); isa_default_check.py only on a git clone"
  echo "PHASE 3 read-only probes: gpu_snapshot.py idle, u4-valu-rate-chain.v1.sh (valu_rate + wmma_rate, ~7); kernel gates: qsa_shared_scan_parity --bench x2 (L3 + O8, ~8)"
  echo "PHASE 4 A/B specs (screen run 1, HIGH >= ${HIGH_BAR} % any case -> rescreen run 2), box minutes: running total starts at the fixed steps ($FIXED_MIN)"
  tot=$FIXED_MIN; cut=
  for e in $SPECS; do
    n=${e%%:*}; r=${e#*:}; nm=${r%%:*}; r=${r#*:}; g=${r%%:*}; m=${r#*:}; x=$(spec_extra $n); m=$((m + x)); tot=$((tot + m))
    if [ -z "$cut" ] && [ $((tot * 60)) -gt "$BUDGET" ]; then cut=1; echo "  ---- CUT LINE: the running total passes $((BUDGET / 60)) min here; from this spec on, a spec runs only when it still fits (the script checks elapsed + estimate)"; fi
    echo "  spec $n $nm gate=$g est ${m} min (builds +$x) total $tot min"
  done
  echo "PHASE 5 profiling: prof-t11.v1.sh, trace-t12.v1.sh, att-t13.v1.sh (each needs PROF_CMD; see its header), gpu_snapshot.py load/after"
  echo "PHASE 6 TAIL, only inside the budget: ctest -L gpu (~30), retained replay (~30), u7-u8-kernel-gate.v1.sh (~20, kernel level only), then specs (264 / 275 / 294 need BL_RUN_<n>=1 after their kernel gate):"
  for e in $TAIL_SPECS; do echo "  spec ${e%%:*} $(echo "${e#*:}" | sed 's/:/ gate=/; s/:/ est /')"; done
  echo "NOT IN THE BATCH: $SKIPPED"
  echo BATCHLEADS_DONE
  exit 0
fi

# ------------------------------------------------------------------ helpers
# [c]lang\+\+ and not [c]lang: the clangd language server of an editor session matches [c]lang (the 2026-11-26 us17 fix, TEST_LEDGER.md T-1027)
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[c]test|[a]btest.py|[t]ask_gate.py|[r]eplay_turns.py|[q]uality_gate.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[b]ench-sweep|[b]ench-sched|[b]ench-retest|[b]ench-final|[r]un-queue-us|[w]in-chain[A-Za-z0-9]*\.sh|[v]alu_rate|[w]mma_rate|[r]etained_replay|[r]ocprofv3|[h]ipflags-build|[k]res-t9|[b]ench-hwq|[b]ench-ablate" >/dev/null 2>&1; }
aa_live() { for p in $(pgrep -f "[r]edo-chainAA\.sh" 2>/dev/null); do case "$(ps -o stat= -p $p 2>/dev/null)" in T*) ;; *) return 0;; esac; done; return 1; }   # a FROZEN AA shell is not a job
bz() { busy || aa_live; }
if bz; then
  echo "REFUSED $(date +%F_%T): a busy-pattern process is running (flag screen / queue / build / test / probe). Nothing was done." >&2
  exit 3
fi
[ -e "$OUT" ] && { echo "REFUSED: $OUT exists (every run uses new directories)" >&2; exit 2; }
[ -e "$ROOT" ] && { echo "REFUSED: $ROOT exists (every run uses new directories)" >&2; exit 2; }
mkdir -p "$OUT" "$ROOT" "$OUT/specs" || { echo "cannot create $OUT / $ROOT" >&2; exit 2; }
say() { echo "$(date +%T) $*" >> "$L"; echo "$*"; }
elapsed() { echo $(( $(date +%s) - T0 )); }
freekb() { df -Pk "$1" | awk 'NR==2{print $4}'; }
STOPPED=
finish() {
  [ -n "$STOPPED" ] && { systemctl --user start pancake.service 2>/dev/null && say "pancake.service started again (this script had stopped it)"; }
  say "free / $(freekb /) KB, $ROOT $(freekb "$ROOT") KB, box time $(elapsed) s, results $OUT"
  say "BATCHLEADS_DONE"
}
abort() { say "ERROR $*"; say "BATCHLEADS_ABORTED $*"; finish; exit 1; }
CUR=
on_signal() { say "signal received"; [ -n "$CUR" ] && kill -TERM $CUR 2>/dev/null; say "BATCHLEADS_ABORTED signal"; finish; exit 1; }
trap on_signal HUP INT TERM
say "START bench-batch-leads.v2 ref=$REF root=$ROOT out=$OUT phases='$PHASES' (PCIe Gen3 run: re-measure the link-bound verdicts on Gen4)"
# /mnt/pancake is a symlink to an NTFS drive: free space of the RESOLVED directory, a write test, an exec-bit test (a noexec mount or a dirty volume mounted read-only stops the chain before any build)
[ "$(freekb "$ROOT")" -ge ${BL_MIN_FREE_KB:-31457280} ] || abort "START: $ROOT has less than 30 GB free ($(freekb "$ROOT") KB): nothing built (4 build trees are planned)"
say "FS $(df -PT "$ROOT" | awk 'NR==2{print $2" "$7" free "$5" KB"}') real=$(readlink -f "$ROOT") (/mnt/pancake -> $PANCAKE_REAL)"
printf '#!/bin/sh
echo exec-ok
' > "$ROOT/.exec_test.sh" && chmod +x "$ROOT/.exec_test.sh" && [ "$("$ROOT/.exec_test.sh" 2>/dev/null)" = "exec-ok" ] || abort "START: $ROOT cannot execute a script (NTFS mounted noexec / read-only after a dirty shutdown?): nothing built"
ln -s .exec_test.sh "$ROOT/.symlink_test" 2>/dev/null && say "FS symlinks ok" || say "NOTE FS: symlinks cannot be created on $ROOT (ninja / cmake do not need them; a tarball with symlinks may warn)"
[ -x "$CM" ] || abort "START: no cmake at $CM (BL_CMAKE)"; [ -n "$NINJA" ] && [ -x "$NINJA" ] || abort "START: no ninja found (BL_NINJA)"; [ -x "$ROCM/bin/hipcc" ] || abort "START: no hipcc under $ROCM (ROCm 10.0 expected, BL_ROCM)"
[ "$(freekb /)" -ge 307200 ] || abort "START: / has less than 300 MB free"
has_phase() { case " $PHASES " in *" $1 "*) return 0;; esac; return 1; }

# the service: stopped only with BL_STOP_SERVICE=1 and only after 3 minutes without a client; started again at the end only if this script stopped it
if systemctl --user is-active --quiet pancake.service 2>/dev/null; then
  if [ -n "${BL_STOP_SERVICE:-}" ]; then
    q=0; while [ $q -lt 3 ]; do
      if [ "$(ss -Htn state established '( sport = :11437 )' 2>/dev/null | wc -l)" -gt 0 ]; then q=0; say "WAIT pancake.service has clients"; else q=$((q+1)); fi; sleep 60; done
    systemctl --user stop pancake.service && STOPPED=1 && say "pancake.service stopped (idle)"
  else
    abort "pancake.service is running: stop it (or BL_STOP_SERVICE=1); an A/B beside a running engine would be void"
  fi
fi

# step NAME LIMIT_SECONDS CMD...   run CMD (a sh -c string), log START / END rc, never abort; rc kept in $OUT/rc.NAME
step() {
  nm=$1; lim=$2; shift 2
  [ "$(freekb /)" -ge 307200 ] || { say "SKIP $nm: / has less than 300 MB free"; echo 9 > "$OUT/rc.$nm"; return 9; }
  say "START $nm $(date +%F_%T) (limit $lim s)"
  timeout -k 100 "$lim" sh -c "$*" > "$OUT/$nm.log" 2>&1 & CUR=$!
  wait $CUR; rc=$?; CUR=
  echo $rc > "$OUT/rc.$nm"
  say "END $nm exit=$rc $(date +%T)"
  [ $rc -eq 0 ] || say "ERROR $nm exit=$rc: $(grep -i -m1 -E 'error|fatal|died|failed|cannot|FAIL' "$OUT/$nm.log" | cut -c1-240)"
  return $rc
}
ok() { [ "$(cat "$OUT/rc.$1" 2>/dev/null)" = "0" ]; }
export PATH=$ROCM/bin:/home/linuxbrew/.linuxbrew/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} ABTEST_PYTHON=$HPY
export ABTEST_SETTLE_AFTER_LONG_S=${ABTEST_SETTLE_AFTER_LONG_S:-120} ABTEST_READY_MAX_S=${ABTEST_READY_MAX_S:-900} ABTEST_PREREAD=${ABTEST_PREREAD:-2}

# cmake options: the reference build's cache supplies the compilers and every STRATA_* option; the batch adds only what it needs
cmake_opts() {
  CMX=
  if [ -f "$CMAKE_REF/CMakeCache.txt" ]; then
    for k in CMAKE_HIP_COMPILER CMAKE_CXX_COMPILER CMAKE_C_COMPILER CMAKE_PREFIX_PATH CMAKE_HIP_FLAGS; do
      v=$(grep -m1 "^$k:" "$CMAKE_REF/CMakeCache.txt" | sed 's/^[^=]*=//'); [ -n "$v" ] && CMX="$CMX -D$k=$v"; done
    for kv in $(grep -E '^STRATA_[A-Za-z0-9_]+:(BOOL|STRING|PATH)=' "$CMAKE_REF/CMakeCache.txt" | grep -v -E '^STRATA_(HIP_VOPD|HIP_EXTRA_FLAGS|ATTN_KV_PREFETCH)' | sed 's/:[A-Z]*=/=/'); do CMX="$CMX -D$kv"; done
    say "CMAKE options copied from $CMAKE_REF/CMakeCache.txt"
  else say "NOTE no $CMAKE_REF/CMakeCache.txt: default cmake line (set BL_CMAKE_EXTRA for the compilers / STRATA_GGML_DIR)"; fi
  CMX="$CMX ${BL_CMAKE_EXTRA:-}"
}

# ------------------------------------------------------------------ PHASE 1: sync, build (default flags), cpu tests, GPU parity
if has_phase 1; then
  say "PHASE 1 sync + build + tests"
  SHA=$(timeout 60 git ls-remote "$REPO_URL" "refs/heads/$REF" 2>/dev/null | cut -f1)
  TGZ=$ROOT/src.tgz
  if [ -n "$SHA" ] && timeout 1200 curl -sfL -o "$TGZ.part" "https://codeload.github.com/rocktboy1982/pancake-strata/tar.gz/$SHA" && tar tzf "$TGZ.part" >/dev/null 2>&1; then
    mv "$TGZ.part" "$TGZ"; mkdir -p "$SRC" && tar xzmf "$TGZ" --no-same-owner --strip-components=1 -C "$SRC" || abort "SYNC: tar failed"   # xmf: mtimes reset, else ninja keeps stale objects
    say "SYNC $REF $SHA -> $SRC"
  else abort "SYNC: download of $REF failed (sha '$SHA')"; fi
  [ -f "$SRC/CMakeLists.txt" ] && [ -f "$SRC/bench/specs/258-mtp-block-verify.json" ] && [ -f "$SRC/bench/specs/292-sampler-f32.json" ] || abort "SYNC: $SRC is not the integration/leads-v2 tree (spec 258 / 292 missing)"
  cmake_opts
  CMAKE_LINE="$CM -S $SRC -B $BUILD -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM=$NINJA -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ -DCMAKE_PREFIX_PATH=$ROCM -DSTRATA_BUILD_TESTS=ON $CMX"   # explicit ROCm 10.0 compilers first; a cache copy may override
  say "CMAKE $CMAKE_LINE"
  step configure 1800 "$CMAKE_LINE" || abort "BUILD: cmake configure failed (see $OUT/configure.log)"
  JOBS=${JOBS:-12}     # 5950X: 16 cores / 32 threads, RAM 60 GB (a hip compile job needs about 2 GB)
  step build 14400 "$CM --build $BUILD --target strata strata_tests -j$JOBS" || abort "BUILD: strata / strata_tests failed (see $OUT/build.log)"
  # the GPU parity targets that exist in this configuration (a missing one is logged, not an error); hip_gdn_chunked_ck is a test of the target hip_gdn_chunked
  PT=
  for t in rdna_mmvq_parity rdna_gr_parity verify_ecap_test s2_expert_grouped_parity spec_block_verify_parity hip_gdn_chunked rdna_chains_parity qsa_shared_scan_parity qsa_qmajor_parity qsa_merge_daily_parity; do
    if "$NINJA" -C "$BUILD" -t targets all 2>/dev/null | grep -q "^$t:"; then PT="$PT $t"; else say "NOTE target $t does not exist in this configuration"; fi
  done
  step build_parity 7200 "$CM --build $BUILD --target $PT -j${JOBS:-8}"
  step ctest_cpu 3600 "cd $BUILD && $CTEST -L cpu --output-on-failure --timeout 120"
  [ -s "$OUT/rc.ctest_cpu" ] && cp "$OUT/rc.ctest_cpu" "$OUT/rc.cpu"
  for t in rdna_mmvq_parity rdna_gr_parity verify_ecap_test s2_expert_grouped_parity spec_block_verify_parity hip_gdn_chunked_ck rdna_chains_parity qsa_shared_scan_parity qsa_shared_scan_parity_on qsa_split_occ_parity qsa_merge_daily_parity_split_occ; do
    if ok build_parity; then step "$t" 1800 "cd $BUILD && $CTEST -R '^$t\$' --output-on-failure --timeout 900"; else say "SKIP parity $t: build_parity failed"; echo 9 > "$OUT/rc.$t"; fi
  done
  # U8: the prefetch kernel is a build macro: its own build directory, the default build stays as it is
  step configure_kvpf 1800 "$(echo "$CMAKE_LINE" | sed "s# -B $BUILD # -B $KVPF #") -DSTRATA_ATTN_KV_PREFETCH=ON"
  # (the kernel library and the parity test only: the strata binary of build-kvpf is built right before spec 275, so a cut spec 275 costs no engine build)
  ok configure_kvpf && step build_kvpf 7200 "$CM --build $KVPF --target qsa_kv_prefetch_parity -j${JOBS:-12}" && \
    step qsa_kv_prefetch_parity 900 "cd $KVPF && $CTEST -R '^qsa_kv_prefetch_parity\$' --output-on-failure --timeout 600"
  # sampler_f32_parity (U2b, LEADS.md Part U): the f32 clones of the sampler tail and the router against the f64 originals on the device; three runs (default, one-block, old sampler),
  # the exit code is 0 only when every bound holds (box command of its header, TEST_LEDGER.md T-1114); rc.sampler_f32_parity = the three together; it gates specs 292 / 293
  step sampler_f32_build 1800 "cd $SRC && hipcc -O2 --offload-arch=gfx1100 -DSTRATA_USE_HIP=1 -include include/strata/platform/hip_compat/cuda_runtime.h -I include/strata/platform/hip_compat -I include -I src tools/pancake/probes/sampler_f32_parity.cu src/kernels/cuda/sampler.cu src/kernels/cuda/router_top10.cu -o $ROOT/sampler_f32_parity"
  if ok sampler_f32_build; then
    step sampler_f32_run1 900 "cd $SRC && $ROOT/sampler_f32_parity"
    step sampler_f32_run2 900 "cd $SRC && STRATA_SAMPLER_ONE_BLOCK=1 $ROOT/sampler_f32_parity"
    step sampler_f32_run3 900 "cd $SRC && STRATA_OLD_SAMPLER=1 $ROOT/sampler_f32_parity"
    if ok sampler_f32_run1 && ok sampler_f32_run2 && ok sampler_f32_run3; then echo 0 > "$OUT/rc.sampler_f32_parity"; else echo 1 > "$OUT/rc.sampler_f32_parity"; fi
  else say "SKIP sampler_f32_parity runs: the hipcc build failed"; echo 9 > "$OUT/rc.sampler_f32_parity"; fi
fi

# ------------------------------------------------------------------ PHASE P: P-REGRESS, the prefill-regression check (owner order 2026-11-27): bench-prefill-regress.v1.sh builds the old pancake main for HIP
# (builds are not measurements), then the two-point prefill benchmark old against new on gfx1100 and the env A/B on the new engine.  It runs ALONE (no other measured step overlaps: this
# script runs one step at a time and the script itself checks for a busy box).  Absent file = a SKIP line (the script may not have been pushed when this batch was written).
if has_phase P; then
  say "PHASE P P-REGRESS (about ${EST_PREG:-120} min)"
  [ -d "$SRC" ] || abort "phase P needs the synced tree $SRC (run phase 1 first)"
  PR=$SRC/tools/pancake/box_chains/bench-prefill-regress.v1.sh
  if [ ! -f "$PR" ]; then say "SKIP P-REGRESS: $PR does not exist in $REF (not pushed when this runbook was written; push it and merge, or copy it in)"
  elif ! sh -n "$PR" 2>/dev/null; then say "SKIP P-REGRESS: sh -n $PR failed"; echo 9 > "$OUT/rc.p_regress"
  elif ! fits ${EST_PREG:-120}; then say "CUT P-REGRESS: elapsed $(( $(elapsed) / 60 )) min + ${EST_PREG:-120} min > budget"
  else step p_regress $(( ${EST_PREG:-120} * 60 * 2 )) "cd $SRC && sh $PR"; fi
fi

# (kres-t9.sh and prof-*.sh match the substring 'bench-' in ANY command line, including this script's own: they are started with KRES_SKIP_BUSY=1 / PROF_SKIP_BUSY=1; this script has
#  already refused a busy box and runs one step at a time)
# ------------------------------------------------------------------ PHASE 2: compile-only tools (no GPU run; they build in their own NEW directories)
if has_phase 2; then
  say "PHASE 2 compile-only tools"
  [ -d "$SRC" ] || abort "phase 2 needs the synced tree $SRC (run phase 1 first)"
  BC=$SRC/tools/pancake/box_chains
  cmake_opts; export HF_CMAKE_EXTRA="$CMX"
  # T9 + T10: a gfx1100 build with the kernel-resource remarks, the code object's notes and the ISA audit (its own build dir under $OUT)
  step kres_t9 14400 "cd $SRC && SRC=$SRC OUT=$OUT/kres STRATA_T9_RUN=1 KRES_SKIP_BUSY=1 sh $BC/kres-t9.sh"
  # S4: which flags this compiler accepts (the two builds of spec 260 run at that spec, inside the time budget; T8 / spec 261 is not in v2)
  step hipflags_probe 900 "HF_ROOT=$HF_ROOT sh $BC/hipflags-probe.v1.sh"
  # the default path of every touched kernel is unchanged: needs a git clone for `git archive <rev>`; the PC did this with SDK 6.2 (T-1104), the box repeats it with LLVM 24
  if [ -d "$SRC/.git" ]; then step isa_default 7200 "cd $SRC && $HPY tools/pancake/isa_default_check.py --rev ${BL_ISA_REV:-origin/port/rdna3-decode} --clang $ROCM/lib/llvm/bin/clang++ --files src/kernels/cuda/elementwise.cu src/kernels/cuda/gdn.cu src/kernels/cuda/ple.cu src/kernels/cuda/qsa.cu src/kernels/cuda/sampler.cu src/kernels/cuda/rdna_mmvq.cu src/kernels/cuda/rdna_gr.cu src/kernels/cuda/qsa_decode_attn.cu"
  else say "SKIP isa_default: $SRC is a tarball sync, not a git clone (do it on a clone: $HPY tools/pancake/isa_default_check.py --rev <port ref>)"; fi
fi

# ------------------------------------------------------------------ PHASE 3: read-only probes (idle box, seconds to minutes of GPU time)
if has_phase 3; then
  say "PHASE 3 probes"
  [ -d "$SRC" ] || abort "phase 3 needs the synced tree $SRC"
  BC=$SRC/tools/pancake/box_chains
  step snap_idle 300 "cd $SRC && $HPY tools/pancake/gpu_snapshot.py --phase idle --out $OUT/snap"
  step valu_wmma_rate 1800 "cd $SRC && sh $BC/u4-valu-rate-chain.v1.sh $SRC"
  # L3 + O8 (lead/L3-O8): its box order = parity must pass (phase 1), then the kernel microbench twice with the GPU alone; spec 294 only if shared is >= 5 % faster than the default kernel (BL_RUN_294=1)
  if ok qsa_shared_scan_parity && ok qsa_shared_scan_parity_on; then
    step shared_scan_bench_1 900 "cd $BUILD && ./qsa_shared_scan_parity --bench"
    step shared_scan_bench_2 900 "cd $BUILD && ./qsa_shared_scan_parity --bench"
    say "NOTE L3 + O8: read $OUT/shared_scan_bench_1.log and _2.log: spec 294 runs only when the shared kernel is >= 5 % faster than default (then set BL_RUN_294=1 and start phase 4 / 6 for it: BL_ONLY_SPECS=294)"
  else say "SKIP shared_scan_bench: qsa_shared_scan_parity / _on did not pass on gfx1100 (a failure = nothing else of L3 + O8 runs)"; fi
fi

# ------------------------------------------------------------------ PHASE 4: the A/B specs of the leads, flag testing protocol (owner 2026-11-20): screen run 1 (--tier screen --drift-check), an arm with a
# case >= HIGH_BAR % earns RESCREEN run 2 (the same screen again, arms = base + the HIGH arms); a verdict needs both runs; never drop on one run, one bundle or a text difference
# (a text difference is flagged, the quality gate decides); stock is compared only in the final comparison.  Arms live in the specs; the registry for the sweep machinery
# is tools/pancake/box_chains/sweep_candidates_leads.json (the frozen sweep_candidates.json is not touched).
fill_spec() {   # fill_spec FILE -> $OUT/specs/FILE (placeholders and the author's build paths replaced by this run's builds; the repo file is untouched)
  f=$1
  sed "s#@UPDATED_SRC@#$SRC#g; s#@UPDATED@#$BUILD#g; s#@CONFIG_PLAIN@#$SRC/configs/pancake/flashnext-iq2_xs-fast-hip.json#g; \
       s#/home/dan/clone-of-d/src/build-win/strata#$BUILD/strata#g; s#/home/dan/clone-of-d/src/build-kvpf/strata#$KVPF/strata#g; \
       s#/mnt/pancake/build-lead-t7s13/strata#$BUILD/strata#g; s#/mnt/pancake/hipflags/#$HF_ROOT/#g; s#$HF_ROOT/build-default-b/#$HF_ROOT/build-default/#g; s#/mnt/pancake/ablate-f16/#$ABL/#g" \
      "$SRC/bench/specs/$f.json" > "$OUT/specs/$f.json"
}
ab() {   # ab NAME LIMIT SPECFILE abtest-flags...
  nm=$1; lim=$2; sp=$3; shift 3
  [ "$(freekb /)" -ge 307200 ] || { say "ERROR $nm: / has less than 300 MB free: not run"; return 9; }
  if bz; then say "SKIP $nm: the box became busy"; return 9; fi
  step "ab_$nm" "$lim" "cd $SRC && ABTEST_PYTHON=$HPY $HPY tools/pancake/abtest.py $sp $* --out $OUT/ab-$nm.jsonl"
  rc=$?
  grep -E "vs .*(better|worse|no difference)|verdict|DRIFT|ORDER EFFECT|STARTQUEUE|STOPQUEUE|INERT|ACTIVE|DECLINED" "$OUT/ab_$nm.log" | cut -c1-220 >> "$L"
  return $rc
}
# budget guard: a spec (or step) runs only when elapsed + its estimate (+ the builds it adds) ends inside BL_BUDGET_S; a cut spec is logged and the NEXT one is still tried (a cheaper one may fit)
fits() {   # fits MINUTES
  [ $(( $(elapsed) + $1 * 60 )) -le "$BUDGET" ]
}
# run_spec ENTRY (num:name:gate:minutes): the whole life of one spec: gate, budget, special builds, screen run 1, decision, rescreen run 2
run_spec() {
  e=$1
  num=${e%%:*}; rest=${e#*:}; name=${rest%%:*}; rest=${rest#*:}; gate=${rest%%:*}; est=${rest#*:}; f=$num-$name
  if [ -n "${BL_ONLY_SPECS:-}" ]; then case " $BL_ONLY_SPECS " in *" $num "*) ;; *) return 0;; esac; fi
  case $gate in
    none) ;;
    cpu) ok cpu || { say "SKIP spec $num: the cpu tests did not pass (gate cpu)"; return 0; } ;;
    hipflags_build) ;;      # built below, inside the budget
    *) ok "$gate" || { say "SKIP spec $num: $gate did not pass (gate)"; return 0; } ;;
  esac
  [ -f "bench/specs/$f.json" ] || { say "SKIP spec $num: bench/specs/$f.json is missing in $REF"; return 0; }
  case " $GATED_SPECS " in *" $num "*)
    eval "gv=\${BL_RUN_$num:-}"
    [ -n "$gv" ] || { say "BELOW CUT spec $num $name: engine A/B only after the kernel-level gate earns it (U7 >= 5 %, U8 >= 10 %, L3 + O8 shared >= 5 %: u7-u8-kernel-gate.v1.sh / shared_scan_bench logs) and BL_RUN_$num=1"; return 0; } ;;
  esac
  est=$((est + $(spec_extra "$num")))
  fits "$est" || { say "CUT spec $num $name: elapsed $(( $(elapsed) / 60 )) min + estimate $est min > budget $((BUDGET / 60)) min (not run; it stays queued for the next batch)"; return 0; }
  case $num in
    275) # U8: the engine of the prefetch build (the parity target was built in phase 1)
      step build_kvpf_strata 7200 "$CM --build $KVPF --target strata -j${JOBS:-12}"; ok build_kvpf_strata || { say "SKIP spec 275: the strata build with STRATA_ATTN_KV_PREFETCH=ON failed"; return 0; } ;;
    260) # S4: TWO builds, default flags and -mllvm -amdgpu-enable-vopd=false (arm default-b = the default binary again: the noise control of the two-binary comparison)
      step hipflags_build_default 14400 "CM=$CM NINJA=$NINJA HF_ROOT=$HF_ROOT HF_SRC=$SRC HF_TAG=default sh $BC/hipflags-build.v1.sh"
      step hipflags_build_vopd-off 14400 "CM=$CM NINJA=$NINJA HF_ROOT=$HF_ROOT HF_SRC=$SRC HF_TAG=vopd-off HF_VOPD=off sh $BC/hipflags-build.v1.sh"
      if ok hipflags_build_default && ok hipflags_build_vopd-off; then echo 0 > "$OUT/rc.hipflags_build"; else echo 1 > "$OUT/rc.hipflags_build"; fi
      ok hipflags_build || { say "SKIP spec 260: the hipflags builds did not both succeed"; return 0; }
      fits 40 && step hipflags_repeat 7200 "HF_ROOT=$HF_ROOT HF_BUILD=$HF_ROOT/build-default sh $BC/hipflags-repeat.v1.sh" ;;
    292|293) say "NOTE spec $num is LOSSY (f32 clone of f64 code): a speed result here is not a verdict, quality_gate.py / task_gate.py decide (retest chain), and it never ships on one run" ;;
    257|277) say "NOTE spec $num is LOSSY: a speed result needs the quality gate before anything ships" ;;
    255) [ -f "$SRC/tools/hip/hipblaslt_table_100401.json" ] || ls "$SRC"/tools/hip/*table* >/dev/null 2>&1 || say "NOTE spec 255: no hipBLASLt table file under tools/hip (arm 'table' falls back to the library default)" ;;
  esac
  fill_spec "$f"
  sp=$OUT/specs/$f.json
  say "SPEC $num $name est $est min, elapsed $(( $(elapsed) / 60 )) min"
  ab "$num-s1" "$LIM_SCREEN" "$sp" --tier screen --drift-check || { say "spec $num screen run 1 failed: no verdict (the next spec still runs)"; return 0; }
  rm -f "$OUT/specs/$num-high.json"
  $HPY tools/pancake/box_chains/chainT-decide.py "$OUT/ab_$num-s1.log" "$sp" "$OUT/specs/$num-high.json" --bar "$HIGH_BAR" --lossy-bar "$HIGH_BAR" > "$OUT/decide-$num.txt" 2>&1
  grep -E "CONFIRM|NONE|WIN|dropped" "$OUT/decide-$num.txt" | cut -c1-230 >> "$L"
  if [ -s "$OUT/specs/$num-high.json" ]; then
    # the rescreen (4 starts) needs about 4 start-times of the spec; skip it only when it would end after the budget (then it is logged as UNFINISHED: run 2 is owed)
    if fits $(( est / 4 + 5 )); then
      ab "$num-s2" "$LIM_RESCREEN" "$OUT/specs/$num-high.json" --tier screen --drift-check
      say "spec $num: run 2 done; verdict needs run 1 + run 2 (two-run rule): record both in TEST_LEDGER.md"
    else say "CUT spec $num run 2: HIGH arm(s) in run 1 but no time for the rescreen (budget): run 2 is OWED, not a verdict"; fi
  else say "spec $num: no arm reached ${HIGH_BAR} % on a case in run 1: no rescreen (n=1: not a refutation, record as 'no benefit observed in run 1')"; fi
}
if has_phase 4; then
  say "PHASE 4 A/B specs (screen, then rescreen of the HIGH arms), budget $((BUDGET / 60)) min, elapsed $(( $(elapsed) / 60 )) min"
  [ -d "$SRC" ] || abort "phase 4 needs the synced tree $SRC"
  [ -x "$BUILD/strata" ] || abort "phase 4 needs $BUILD/strata (phase 1)"
  cd "$SRC" || abort "no $SRC"
  BC=$SRC/tools/pancake/box_chains
  $HPY tools/pancake/spec_lint.py --dir bench/specs --quiet > "$OUT/spec_lint.txt" 2>&1; say "HEADER spec_lint exit=$?"
  grep -q ABTEST_QUEUEDIAG tools/pancake/abtest.py && { export ABTEST_QUEUEDIAG=1; say "HEADER ABTEST_QUEUEDIAG=1 (S2 queue layout lines; hqds needs root: shared=NA without it)"; }
  export ABTEST_DISPATCH_REPORT=1; say "HEADER ABTEST_DISPATCH_REPORT=1 (U3 served-path census lines in every spec)"
  say "SKIP spec 270 (T7 decode copy batch, STRATA_PF_COPY_BATCH re-run): needs ROCm 10.2 / HIP 7.17 and the box has ROCm 10.0 only (owner install pending); specs 253 / 254: S1 measured by the port (T-1028)"
  step snap_before_ab 300 "cd $SRC && $HPY tools/pancake/gpu_snapshot.py --phase before-ab --out $OUT/snap"
  for e in $SPECS; do run_spec "$e"; done
  step snap_after_ab 300 "cd $SRC && $HPY tools/pancake/gpu_snapshot.py --phase after-ab --out $OUT/snap"
fi

# ------------------------------------------------------------------ PHASE 5: profiling chains T11 / T12 / T13 (last: the profiler slows the engine); each needs PROF_CMD (one short request to the built engine); about 90 min
if has_phase 5; then
  say "PHASE 5 profiling chains"
  [ -d "$SRC" ] || abort "phase 5 needs the synced tree $SRC"
  BC=$SRC/tools/pancake/box_chains
  if [ -z "${PROF_CMD:-}" ]; then
    say "NEEDS-OWNER phase 5: set PROF_CMD to the engine command that answers one short request (header of $BC/prof-t11.v1.sh); T11 / T12 / T13 not run"
  elif ! fits 90; then say "CUT phase 5 profiling: elapsed $(( $(elapsed) / 60 )) min + 90 min > budget"
  else
    step prof_t11 3600 "cd $SRC && PROF_ROOT=$OUT/prof PROF_SKIP_BUSY=1 STRATA_T11_RUN=1 sh $BC/prof-t11.v1.sh"
    step trace_t12 3600 "cd $SRC && PROF_ROOT=$OUT/prof PROF_SKIP_BUSY=1 STRATA_T12_RUN=1 sh $BC/trace-t12.v1.sh"
    step att_t13 3600 "cd $SRC && PROF_ROOT=$OUT/prof PROF_SKIP_BUSY=1 STRATA_T13_RUN=1 sh $BC/att-t13.v1.sh"
  fi
fi

# ------------------------------------------------------------------ PHASE 6: TAIL, only inside the budget: the default-path GPU sweep, the retained replay, then the lower-priority specs
if has_phase 6; then
  say "PHASE 6 tail, elapsed $(( $(elapsed) / 60 )) min of $((BUDGET / 60))"
  [ -d "$SRC" ] || abort "phase 6 needs the synced tree $SRC"
  BC=$SRC/tools/pancake/box_chains
  cd "$SRC" || abort "no $SRC"
  # the default-path control of U7 / U8 and the sweep of the existing GPU tests (bitwise, switch off): a failure here is a regression of the default
  if fits 30; then step ctest_gpu 7200 "cd $BUILD && $CTEST -L gpu --output-on-failure --timeout 900 -E '^(ple_parity|platform_memory_test)\$'"; else say "CUT ctest_gpu (budget)"; fi
  if fits 30; then step retained_replay 3600 "cd $SRC && OUT=$OUT/probe-chained sh $BC/probe-chained.v1.sh"; else say "CUT retained_replay (budget)"; fi
  if fits 20; then step u7_u8_kernel_gate 3600 "cd $SRC && sh $BC/u7-u8-kernel-gate.v1.sh $SRC $BUILD $KVPF"; else say "CUT u7_u8_kernel_gate (budget)"; fi
  for e in $TAIL_SPECS; do run_spec "$e"; done
  step snap_end 300 "cd $SRC && $HPY tools/pancake/gpu_snapshot.py --phase end --out $OUT/snap"
fi
finish
