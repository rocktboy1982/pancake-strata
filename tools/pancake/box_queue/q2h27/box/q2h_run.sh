#!/bin/sh
# BOX-QUEUE PATCHED COPY of tools/pancake/box_queue/q2h27/q2h_run.sh (branch head ef12a7500): ONE command changed: the q2hmk unit test runs without -I (isolated mode drops the cwd from sys.path: ModuleNotFoundError serve). Original untouched in the branch.
# q2h_run.sh STAGE [--check]  - the Q2_0 hybrid screens of branch port/v0227-q20 (specs 1920 / 1921 / 1922).  PC-written 2026-12-06, NOT RUN, NOT queued.
#   q2hmk    worktree of the branch (python / harness / specs only, NO build: the engine is the existing build-pos27-102)                   (ESTIMATE 1-2 min)
#   q2hpwr   spec 1920  GPU power profile COMPUTE x ECAP 2x2, confirm tier, with a read-only sysfs sampler beside it                          (ESTIMATE 45-55 min)
#   q2hlook  spec 1921  ECAP x --lookup-max-t 8 / 12, screen tier                                                                           (ESTIMATE 40-45 min)
#   q2hprof  spec 1922  Q2_0-built expert profile (built from the Q2_0 routing trace here, then screened)                                   (ESTIMATE 3 min build + 30 min screen)
# ORDER the owner should queue them (nothing here queues anything): q2hmk, q2hpwr first (the only measured +7..+13% lever, never run on Q2_0 and never crossed with ECAP), then q2hlook (the
#   biggest uncertain upside), q2hprof last (offline model says the effect is confined to the first request after a start).  Owner rule: screen + at most ONE follow-up per feature.
# Source of the tree: a bundle of branch port/v0227-q20 made on the PC: $D/nb/q2h27.bundle (ref refs/heads/port/v0227-q20) + head file $D/nb/q2h27.head (the sha the bundle must give).
# Needs on the box (nothing here installs them): build-pos27-102 (the shipping binary on ROCm 10.2), its 73-row table, the root helper /usr/local/sbin/s1-pwr-root (installed by the s1-pwr stage, root-owned,
#   sudo -n allowed for its three argument forms), the Q2_0 shard on the nvme (not a symlink to the HDD: stages q20ret / q20park decide that), the trace $D/q20build/trace/q20.trace for q2hprof.
# Guards (nothing started): rc 2 inputs, rc 3 floors / busy, rc 6 power state not as the sampler needs.  Last line Q2H_DONE stage=NAME rc=N.  Run as `sh /abs/q2h_run.sh NAME`.
set -u
STAGE=${1:-}; MODE=${2:-}
case "$STAGE" in q2hmk|q2hpwr|q2hlook|q2hprof) ;; *) echo "usage: sh q2h_run.sh q2hmk|q2hpwr|q2hlook|q2hprof [--check]"; exit 2;; esac
D=${Q2H_D:-/home/dan/clone-of-d/pancake-box/leads-test}
R=$D/results; QR=$R/q2h; mkdir -p "$QR"
PY=${Q2H_PY:-$D/venv/bin/python3}; [ -x "$PY" ] || PY=$(command -v python3)
ROCM=${Q2H_ROCM:-/opt/rocm/core-10.2}
NVME=$D; FLOOR_GIB=25
EXE=$D/build-pos27-102/strata; TAB=$D/build-pos27-102/tuning/gfx1100-hipblaslt-100500.txt
TREE=$D/q2hwt; BND=${Q2H_BND:-$D/nb/q2h27.bundle}; HEADF=${Q2H_HEADF:-$D/nb/q2h27.head}
SHARD=${Q2H_SHARD:-/home/dan/clone-of-d/Strata-data/models/Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf}
HELPER=/usr/local/sbin/s1-pwr-root
PDEV=${S1_PWR_DEV:-/sys/class/drm/card1/device}
say() { echo "[q2h $STAGE $(date +%T)] $*" | tee -a "$QR/$STAGE.log"; }
finish() { echo "$1" > "$R/$STAGE.rc"; echo "Q2H_DONE stage=$STAGE rc=$1"; exit "$1"; }
free_gib() { df -P --block-size=1G "$1" 2>/dev/null | awk 'NR==2{print $4}'; }
busy() { pgrep -x strata >/dev/null 2>&1 || [ -f "$D/LEADS_PAUSE" ]; }
need_disk() { [ "$(free_gib "$NVME")" -ge "$FLOOR_GIB" ] 2>/dev/null || { say "ERROR free disk $(free_gib "$NVME") GiB is below the $FLOOR_GIB GiB floor"; finish 3; }; }
need_disk
if [ "$STAGE" = q2hmk ]; then
  [ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF (made on the PC: git bundle create q2h27.bundle port/v0227-q20; git rev-parse port/v0227-q20 > q2h27.head)"; finish 2; }
  [ "$MODE" = "--check" ] && { say "check only: inputs present"; echo "Q2H_DONE stage=$STAGE rc=0 (check)"; exit 0; }
  cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
  git bundle verify -q "$BND" > "$QR/q2hmk.verify.txt" 2>&1 || { say "ERROR bundle does not verify"; finish 2; }
  git fetch -q -f "$BND" "refs/heads/port/v0227-q20:refs/heads/nbq2h" || { say "ERROR bundle fetch"; finish 2; }
  [ "$(git rev-parse nbq2h)" = "$(cat "$HEADF")" ] || { say "ERROR head of nbq2h $(git rev-parse nbq2h) is not $(cat "$HEADF")"; finish 2; }
  [ -d "$TREE" ] || git worktree add -q --detach "../q2hwt" nbq2h || { say "ERROR worktree add"; finish 2; }
  git -C "$TREE" checkout -q -f --detach nbq2h; git -C "$TREE" log --oneline -1 | tee "$R/q2hmk-head.txt"
  [ -f "$TREE/terminal/serve/gpu_power.py" ] && grep -q -a -F "STRATA_GPU_POWER_PROFILE" "$TREE/terminal/data/settings-register.json" || { say "ERROR the tree lacks the q2h27 files"; finish 2; }
  ( cd "$TREE/terminal" && PYTHONDONTWRITEBYTECODE=1 "$PY" -m unittest serve.test_gpu_power ) > "$QR/q2hmk.unittest.txt" 2>&1; urc=$?
  say "unit tests of gpu_power.py rc=$urc ($(tail -1 "$QR/q2hmk.unittest.txt" | cut -c1-80))"
  [ "$urc" = 0 ] || finish 1
  say "Q2HMK_USABLE tree=ok"; finish 0
fi
# ---- the screens
case "$STAGE" in
  q2hpwr)  SPECN=1920-q2h-power-profile-x-ecap; CAP=4200; TIER=confirm; REPS=3;;
  q2hlook) SPECN=1921-q2h-ecap-wide-lookup;     CAP=3300; TIER=screen;  REPS=1;;
  q2hprof) SPECN=1922-q2h-q20-profile;          CAP=2700; TIER=confirm; REPS=3;;
esac
[ -x "$EXE" ] && [ -f "$TAB" ] || { say "ERROR no $EXE or $TAB"; finish 2; }
[ -f "$R/q2hmk.rc" ] && [ "$(cat "$R/q2hmk.rc")" = 0 ] || { say "ERROR q2hmk.rc is not 0 (stage q2hmk first)"; finish 2; }
[ -f "$TREE/bench/specs/$SPECN.json" ] && [ -f "$TREE/tools/pancake/abtest.py" ] || { say "ERROR the tree $TREE lacks the spec or the harness"; finish 2; }
[ -f "$SHARD" ] && [ ! -L "$SHARD" ] || { say "ERROR the Q2_0 shard is missing or a symlink to the HDD (run q20ret first): no measurement is ever taken off the HDD"; finish 2; }
busy && { say "ERROR box busy"; finish 3; }
if [ "$STAGE" = q2hpwr ]; then
  [ -x "$HELPER" ] && [ "$(stat -c %U "$HELPER" 2>/dev/null)" = root ] && sudo -n "$HELPER" status >/dev/null 2>&1 || { say "ERROR the root helper $HELPER is not installed root-owned or sudo -n is not allowed for it (the s1-pwr grant): GPU untouched"; finish 6; }
  LV=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null)
  case "$LV" in manual) say "ERROR the GPU is already at level manual: not the state 'as found' the A arms need (restore it first: sudo -n $HELPER restore)"; finish 6;; esac
fi
if [ "$STAGE" = q2hprof ]; then
  TR=$D/q20build/trace/q20.trace; PRF=$D/q2h/profile-q20.bin; mkdir -p "$D/q2h"
  [ -f "$TR" ] || { say "ERROR no $TR"; finish 2; }
  [ -f "$TREE/terminal/tools/make_profile.py" ] || { say "ERROR no make_profile.py in the tree"; finish 2; }
  [ -f "$PRF" ] || "$PY" -I "$TREE/terminal/tools/make_profile.py" "$TR" --reorder --no-base --out "$PRF" > "$QR/q2hprof.make.txt" 2>&1 || { say "ERROR make_profile failed (see $QR/q2hprof.make.txt)"; finish 1; }
  say "profile $PRF $(stat -c %s "$PRF") bytes sha256 $(sha256sum "$PRF" | cut -c1-16)"
  "$PY" -I "$TREE/tools/pancake/q20_locality.py" "$TR" --requests "$D/q20build/trace/q20.requests.json" --profile "$PRF" > "$QR/q2hprof.locality.txt" 2>&1 || say "WARN locality tool rc!=0"
  head -12 "$QR/q2hprof.locality.txt" | tee -a "$QR/$STAGE.log"
fi
[ "$MODE" = "--check" ] && { say "check only: inputs present"; echo "Q2H_DONE stage=$STAGE rc=0 (check)"; exit 0; }
export PATH=$ROCM/bin:$PATH LD_LIBRARY_PATH=$ROCM/lib ROCM_PATH=$ROCM HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 ABTEST_PYTHON=$PY ABTEST_PREREAD=0 TMPDIR=$D/tmp STRATA_ROCM_ROOT=$ROCM
mkdir -p "$TMPDIR"; STAMP=$(date +%Y%m%d-%H%M%S)
( cd "$TREE" && "$PY" tools/pancake/spec_lint.py --dir "$TREE/bench/specs" --quiet > "$QR/$STAGE-$STAMP.lint" 2>&1 ); say "spec_lint rc=$? ($(tail -1 "$QR/$STAGE-$STAMP.lint" | cut -c1-100))"
: > "$QR/engine.log"
SAMP=
if [ "$STAGE" = q2hpwr ]; then   # read-only sampler: which power state was live when (audit of which arm ran under COMPUTE)
  ( while :; do echo "$(date +%s) level=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null) profile=$(sed -n 's/^ *\([0-9][0-9]*\) *[A-Z0-9_]*\*:.*/\1/p' "$PDEV/pp_power_profile_mode" 2>/dev/null | head -1)"; sleep 5; done ) >> "$QR/pwr-state.log" 2>&1 &
  SAMP=$!
fi
{ echo "Q2H_HEADER stage=$STAGE spec=$SPECN stamp=$STAMP tier=$TIER reps=$REPS"; echo "binary=$EXE sha256=$(sha256sum "$EXE" | cut -d' ' -f1) head=$(head -1 "$R/q2hmk-head.txt" 2>/dev/null)"
  echo "rocm=$ROCM memlock_kb=$(ulimit -l) nvme_free_gib=$(free_gib "$NVME") power_level=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null)"; } | tee "$QR/$STAGE-$STAMP.header"
say "abtest start $(date +%T) (timeout $CAP s)"
( cd "$TREE" && timeout -k 100 "$CAP" "$PY" tools/pancake/abtest.py "bench/specs/$SPECN.json" --tier "$TIER" --reps "$REPS" --retries 1 --out "$QR/$STAGE-$STAMP.jsonl" > "$QR/$STAGE-$STAMP.stdout" 2>&1 ); arc=$?
say "abtest rc=$arc (124 = the cap ended it)"
[ -n "$SAMP" ] && kill "$SAMP" 2>/dev/null
if [ "$STAGE" = q2hpwr ]; then   # never leave the GPU in the profile: the server restores at exit, this is the belt and braces
  sudo -n "$HELPER" restore >> "$QR/$STAGE.log" 2>&1
  LV1=$(cat "$PDEV/power_dpm_force_performance_level" 2>/dev/null); say "power level after the run: $LV1 (found: $LV)"
  [ "$LV1" = "$LV" ] || { say "STATE NOT RESTORED: found $LV, now $LV1. By hand: echo $LV | sudo tee $PDEV/power_dpm_force_performance_level; echo 0 | sudo tee $PDEV/pp_power_profile_mode"; arc=7; }
fi
cp -p "$QR/engine.log" "$QR/$STAGE-$STAMP.engine.log" 2>/dev/null
[ -s "$QR/$STAGE-$STAMP.engine.log" ] || { say "ERROR no engine log lines (see $QR/$STAGE-$STAMP.stdout)"; finish 7; }
for pat in "hipBLASLt tuning enabled \(73 rows" "STRATA_GPU_POWER_PROFILE: COMPUTE active" "version mismatch" "no tuning table" "cannot open tuning file" "resident RAM mode"; do
  say "engine log count '$pat': $(grep -a -c -E "$pat" "$QR/$STAGE-$STAMP.engine.log")"
done
say "VOID reading: 'version mismatch' / 'no tuning table' / 'cannot open tuning file' / 'resident RAM mode' > 0 = the arm did not test what it says; judge from the verdict files, fast-regime rows only"
say "free: nvme $(free_gib "$NVME") GiB"
echo "Q2H_DONE stage=$STAGE rc=$arc"; finish "$arc"
