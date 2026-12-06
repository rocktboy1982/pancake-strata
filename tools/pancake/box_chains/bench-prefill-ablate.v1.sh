#!/bin/sh
# bench-prefill-ablate.v1.sh - WHAT CAUSES THE PROMPT TOK/S GAIN of the `updated` build over stock upstream v0.2.16? (T-1221; owner question 2026-11-29: "there is
# certainly an improvement on the prefill (our updated build vs stock); can we analyse what is causing it?").  WRITTEN AND DRY-RUN ONLY on 2026-11-29 (sh -n, BL_DRY=1,
# prefill_ablate.py selftest on the PC); NOT STARTED: the box belongs to the port session, the EXL3 waiter and the leads-test agent (one engine at a time, MOD_PLAN.md
# section 9 (d)); the queue request is in MOD_PLAN.md.  Idle box only.
# WHAT: prefill only (cases long1k, long3k, long64k = prompt tok/s of ONE cold prompt of 1K / 3K / 64K tokens, the engine's own log line), 3 reps (one start per rep, ABBA
#   rounds: forward / reverse / forward), regime canary on every start (--regime-all, a slow start is discarded and redone), idle >= 120 s before every start
#   (ABTEST_SETTLE_MIN_S) and after long runs (ABTEST_SETTLE_AFTER_LONG_S), ABTEST_PREREAD=2 as the final race (AGENTS.md flag protocol rules 2 and 12).
#   Arms start from the race arm `updated` exactly (T-1030: bench/results/2026-11-27-box-5950x-us17-rest/final/final-long.json, minus POOL_FUSE_PHASES per T-1197).
#   Blocks of <= 4 arms with a base start after every 2 arms (`full`, a, a, `full-m3`, a, a, `full-late`): every arm is judged against the base starts around it.
# STAGES (PA_STAGE, default A):
#   A  spec 360, leave-one-out: full minus one of 8 coarse groups (table; rdna-kernels; pf-kernels; gdn; staging; cpu-share; placement-data; rest) - 2 blocks, 42 starts, ~3.2 h
#   B  spec 361, add-one-from-stock: stock, stock+table, bare (the build-us binary with the stock config: the source-level difference), bare + one group, bare + all
#      prompt groups - 2 blocks, 42 starts, ~3.2 h (stock arms inside an ablation: owner order 2026-11-29; AGENTS.md rule 8 keeps them out of flag SCREENS)
#   C  spec 362, CONDITIONAL split of the groups A / B flag (PA_ONLY=<arm names or substrings>, e.g. PA_ONLY=pf-kernels,rdna-kernels -> the blocks that hold such arms)
# READING (prefill_ablate.py table): LOO gain of a group = full / minus-group - 1, add gain = plus-group / bare - 1; the sum of the add gains against plus-all-prefill
#   shows interaction (the per-flag screens of the 5700G era never showed it: removing one flag of a fused path left the rest working); stock -> bare = source-level
#   defaults; bare -> plus-all-prefill = the flags; plus-all-prefill -> full = the `rest` keys (control).  Gaps it closes: T-1220 / T-1170 notes and MOD_PLAN.md "PREFILL ATTRIBUTION".
# RULES (as bench-prefill-regress.v2.sh): box jobs never overlap (busy()); pancake.service stopped only after 3 idle minutes without a client and left down for the
#   scheduler; nothing is deleted or overwritten (a second run of a tag refuses; PA_TAG=<x> makes a new set); / needs 300 MB.  Results /home/dan/auto-runs/benchprefill/<tag>/,
#   binaries are the existing ones of the race (/mnt/pancake/benchus/build-us, build-up): this chain builds nothing.  Marker: last log line WINBENCHPFABL_DONE.
#   The file name has no "win-chain", "redo-chain" or "tail-chain": no busy() of another chain sees it.
# DRY RUN: BL_DRY=1 sh bench-prefill-ablate.v1.sh   prints every step and command, runs nothing, writes only to stdout.  sh -n checks the syntax.
PA_TAG=${PA_TAG:-a1}; PA_STAGE=${PA_STAGE:-A}; BL_DRY=${BL_DRY:-0}; PA_ONLY=${PA_ONLY:-}
case $PA_STAGE in A) SPECF=360-prefill-ablate-loo.json; KIND=loo; BASEARM=full;; B) SPECF=361-prefill-ablate-add.json; KIND=add; BASEARM=bare;;
  C) SPECF=362-prefill-ablate-split.json; KIND=loo; BASEARM=full;; *) echo "PA_STAGE must be A, B or C"; exit 2;; esac
S=/home/dan/clone-of-d/src; R=$S/Strata-win; L=${BL_LOG:-$S/$(basename "$0" .sh).log}; O=/home/dan/auto-runs/benchprefill/$PA_TAG-$PA_STAGE; T=$O/work
PM=/mnt/pancake/benchpf; USB=/mnt/pancake/benchus; HN=$PM/harness; NEWEXE=$USB/build-us/strata; UPEXE=$USB/build-up/strata; USSRC=$USB/src-us
. "$(dirname "$0")/../rocm_root.sh"   # STRATA_ROCM_ROOT, else the highest /opt/rocm/core-X.Y; one line + exit 3 when unusable
ROCM=$STRATA_ROCM_ROOT; DATA=/home/dan/clone-of-d/Strata-data; REPO_URL=https://github.com/rocktboy1982/pancake-strata.git
T0=$(date +%s); BUDGET=${BENCH_BUDGET_S:-21600}; POLL=5
export PATH=$ROCM/bin:$R/.venv/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib HIP_VISIBLE_DEVICES=0
HPY=${BENCH_HARNESS_PY:-$R/.venv/bin/python}; export HPY ABTEST_PYTHON=$HPY ABTEST_SETTLE_AFTER_LONG_S=120 ABTEST_SETTLE_MIN_S=120 ABTEST_PREREAD=${ABTEST_PREREAD:-2}
say() { if [ "$BL_DRY" = 1 ]; then echo "[dry] $*"; else echo "$*" >> $L; fi; }
x() { if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: $*"; return 0; fi; "$@"; }
busy() { pgrep -f "[c]make --build|[n]inja|[c]lang\+\+|[c]c1plus|[c]test|[a]btest.py|[t]ask_gate.py|[r]eplay_turns.py|[q]uality_gate.py|[n]ight_queue.py|[s]erve/server.py|[s]trata --serve|[c]onv_trace.py|[a]uto-chain|[a]uto-post|[i]q_avx2_parity|[t]tft_bench.py|[w]in-chain[A-Za-z0-9]*\.sh|[x-z]tail-chain[A-Z]\.sh|[a]fter7|[b]ench-(updated(AA|RD)|diagUS|exact|rdgate|sweep|retest|final-us|hwq|sched|buildonly|prefill-regress)[.a-z0-9]*\.sh|[r]un-queue-us[0-9]*\.sh|[r]edo-chainAA\.sh|[c]hain[0-9]*\.sh" >/dev/null 2>&1; }
QI=${BENCH_PREIDLED:-0}
wait_idle() { [ "$BL_DRY" = 1 ] && { echo "[dry] wait_idle: 3 clean polls of 60 s (2 of 15 s when scheduled)"; return 0; }
  if [ "$QI" = 1 ]; then q=0; while [ $q -lt 2 ]; do if busy; then q=0; sleep 15; else q=$((q+1)); sleep 15; fi; done; else q=0; while [ $q -lt 3 ]; do if busy; then q=0; sleep 60; else q=$((q+1)); sleep 60; fi; done; QI=1; fi; }
elapsed() { echo $(( $(date +%s) - T0 )); }
left() { echo $(( BUDGET - $(elapsed) )); }
clients() { ss -Htn state established '( sport = :11437 )' 2>/dev/null | wc -l; }
freekb() { df -Pk "$1" 2>/dev/null | awk 'NR==2{print $4}'; }
finish() { say "service stays down (the scheduler decides) $(date +%T); / free $(freekb /) KB, box time $(elapsed) s"; [ "$BL_DRY" = 1 ] || echo WINBENCHPFABL_DONE >> $L; }
abort() { say "ERROR $*"; say "WINBENCHPFABL_ABORTED: $*"; finish; exit 1; }
errline() { pat='error|fatal|abort|died|failed|needs|cannot|exception|terminate|no such|not found|unrecognized|unknown'
  a=$(grep -i -m1 -E "$pat" "$1" 2>/dev/null | cut -c1-240); [ -n "$a" ] || a=$(grep -m1 . "$1" 2>/dev/null | cut -c1-240)
  e=; for f in "$2"/*.engine.log "$2"/*.out; do [ -f "$f" ] || continue; e=$(grep -i -E "$pat" "$f" 2>/dev/null | tail -n 1 | cut -c1-240); [ -n "$e" ] && break; done
  echo "first error line of the stdout: [$a]; engine log: [$e]"; }
on_signal() { say "signal received $(date +%T): the chain ends (a running abtest keeps its own watchdog)"; say "WINBENCHPFABL_ABORTED: signal"; finish; exit 1; }
trap on_signal HUP INT TERM
ab() {  # ab NAME LIMIT SPEC flags...: one abtest run from the synced harness, its own session under timeout
  nm=$1; lim=$2; sp=$3; shift 3
  say "START $nm $(date +%F_%T) (limit $lim s, budget left $(left) s)"
  if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: cd $HN && setsid timeout -k 100 $lim $HPY tools/pancake/abtest.py $sp $* --out $O/$nm.jsonl > $O/$nm.stdout"; return 0; fi
  ( cd $HN && setsid timeout -k 100 $lim "$HPY" tools/pancake/abtest.py "$sp" "$@" --out $O/$nm.jsonl > $O/$nm.stdout 2>&1 ); rc=$?
  say "END $nm exit=$rc $(date +%T)"
  [ $rc -eq 0 ] || say "ERROR $nm exit=$rc: $(errline $O/$nm.stdout $O/$nm) (the rows that were measured stand)"
  grep -E "ORDER EFFECT|DRIFT|SETTLE|REGIME" $O/$nm.stdout 2>/dev/null | cut -c1-220 >> $L
  return $rc; }

# ------------------------------------------------------------------ 0. refuse a second run, service down, idle, prerequisites
if [ "$BL_DRY" != 1 ]; then
  mkdir -p $O $T $PM || abort "cannot create $O / $PM"; echo "START $(date +%F_%T) prefill ablation stage $PA_STAGE ($PA_TAG)" >> $L
  [ -e $O/blocks.done ] && abort "this set ($PA_TAG-$PA_STAGE) was run before ($O/blocks.done exists): nothing is overwritten (PA_TAG=<new> for another)"
else echo "[dry] START prefill ablation stage $PA_STAGE ($PA_TAG); spec $SPECF; log would be $L; results $O"; fi
if [ "$BL_DRY" = 1 ]; then echo "[dry] stop pancake.service after 3 idle minutes without a client on :11437 (never start it again here)"
elif systemctl --user is-active --quiet pancake.service; then
  q=0; while [ $q -lt 3 ]; do if [ "$(clients)" -gt 0 ]; then q=0; say "WAIT service has clients $(date +%T)"; else q=$((q+1)); fi; sleep 60; done
  systemctl --user stop pancake.service; say "service stopped (idle) $(date +%T)"
else say "service already stopped"; fi
wait_idle
if [ "$BL_DRY" != 1 ]; then
  [ "$(freekb /)" -ge 307200 ] || abort "/ has $(freekb /) KB free (< 300 MB)"
  miss=; for f in $ROCM/bin/rocminfo $NEWEXE $UPEXE $USSRC/terminal/tools/hip/gfx1100-hipblaslt-100401.txt $HPY \
                  $DATA/packs/iq2_xs/tokenizer $DATA/mtp/rt $DATA/models/IQ2_XS/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf; do [ -e "$f" ] || miss="$miss $f"; done
  [ -z "$miss" ] || abort "PREREQ missing:$miss (the binaries are the ones of the final race T-1030: this chain builds nothing)"
  rocminfo 2>/dev/null | grep -q -E "Name: +gfx1100" || abort "PREREQ rocminfo lists no gfx1100 device (HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES)"
  say "PREREQ ok $(date +%T); build-us $(stat -c %s $NEWEXE) bytes, build-up $(stat -c %s $UPEXE) bytes"
else echo "[dry] PREREQ: rocminfo gfx1100, $NEWEXE, $UPEXE, the gfx1100 table in $USSRC, model + pack + mtp files"; fi

# ------------------------------------------------------------------ 1. harness (pinned by SWEEP_HARNESS_SHA; must hold this chain, prefill_ablate.py and specs 360-362), mtimes reset (tar xmf)
SHA=${SWEEP_HARNESS_SHA:-$(timeout 60 git ls-remote $REPO_URL refs/heads/port/rdna3-decode 2>/dev/null | cut -f1)}
if [ "$BL_DRY" = 1 ]; then echo "[dry] SYNC harness: curl codeload tar.gz/\$SHA -> tar xzmf --strip-components=1 -C $HN (needs abtest.py, prefill_ablate.py, bench/specs/$SPECF, the plain-upstream config)"
else
  HARN=$PM/harness-abl.tgz; rm -f $HARN.part
  if [ -n "$SHA" ] && timeout 1200 curl -sfL -o $HARN.part https://codeload.github.com/rocktboy1982/pancake-strata/tar.gz/$SHA && tar tzf $HARN.part >/dev/null 2>&1; then mv $HARN.part $HARN; say "SYNC harness: port/rdna3-decode $SHA"
  else abort "SYNC harness download failed"; fi
  mkdir -p $HN && tar xzmf $HARN --no-same-owner --strip-components=1 -C $HN || abort "SYNC harness tar failed"
  for need in tools/pancake/abtest.py tools/pancake/box_chains/prefill_ablate.py bench/specs/$SPECF configs/pancake/flashnext-iq2_xs-plain-upstream.json; do
    [ -f "$HN/$need" ] || abort "SYNC: $need is missing in the synced harness (push this change first)"; done
fi
PA() { x "$HPY" $HN/tools/pancake/box_chains/prefill_ablate.py "$@"; }
if [ "$BL_DRY" = 1 ]; then echo "[dry] BLOCKS: $HPY prefill_ablate.py blocks $HN/bench/specs/$SPECF --out-dir $O/specs ${PA_ONLY:+--only $PA_ONLY}  (stage A: 2 blocks b01 b02 of 7 starts per round; stage B: 2 blocks)"; BL="${SPECF%.json}-b01 ${SPECF%.json}-b02"
else BL=$($HPY $HN/tools/pancake/box_chains/prefill_ablate.py blocks $HN/bench/specs/$SPECF --out-dir $O/specs ${PA_ONLY:+--only $PA_ONLY}) || abort "block writer failed"
  [ -n "$BL" ] || abort "no block selected (PA_ONLY=$PA_ONLY)"; say "BLOCKS $(echo $BL | tr '\n' ' ')"; fi

# ------------------------------------------------------------------ 2. blocks: one abtest run each (confirm tier, 3 reps = 3 starts per arm, ABBA rounds, regime canary on every start, robust outliers)
CONF="--tier confirm --reps 3 --warmup 1 --outlier robust --reclaim-max 3 --no-early-stop --regime-all --regime-pause 120 --regime-retries 2"
wait_idle
for b in $BL; do
  if [ "$BL_DRY" != 1 ] && [ $(left) -lt 5400 ]; then say "block $b skipped: $(left) s of the budget left (a block takes ~1.6 h)"; continue; fi
  ab $b 9000 $O/specs/$b.json $CONF; wait_idle
done
[ "$BL_DRY" = 1 ] || date +%F_%T > $O/blocks.done

# ------------------------------------------------------------------ 3. table
if [ "$BL_DRY" = 1 ]; then echo "[dry] RUN: $HPY prefill_ablate.py table --jsonl $O/*-b*.jsonl --base $BASEARM --kind $KIND > $O/table.txt"
else $HPY $HN/tools/pancake/box_chains/prefill_ablate.py table --jsonl $(ls $O/*-b*.jsonl) --base $BASEARM --kind $KIND > $O/table.txt 2>&1; cat $O/table.txt >> $L; fi
finish
