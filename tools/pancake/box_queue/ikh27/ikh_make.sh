#!/bin/sh
# ikh_make.sh  (stage ikhmake)   PC-written 2026-12-06, NOT RUN, NOT QUEUED.  Branch port/v0227-inkling (dev-v0227 + STRATA_INK_LOOKUP).
# Builds the Inkling engine of that branch against ROCm core-10.2 into $D/build-ikh-102 (own worktree $D/ikhwt, own branch ikh27 in $D/wt; nothing existing is touched) and copies the
# binary to $D/bin/ink-ikh.bin with its sha256 in results/ink_ikh_bin.sha256.  Recipe = the 10.2 half of nb_make.sh: p102_make.sh with REFCACHE = the CMakeCache of the 10.0 dev27 build
# (identical options, only ROCm differs).  Input files (made on the PC, copied by hand to $D/ikh/):  ikh27.bundle  (thin: <base>..port/v0227-inkling)  and  ikh27.head  (the sha of the branch head).
# Guards: rc 2 inputs / bundle / head, rc 3 disk below 25 GiB or box busy.  Proof strings of the binary (rc 5 when absent): the new switch, its startup text, the dev27 members.
# Host test: ink_lookup_test is run when the build made it (rc recorded, not a gate).   Result: results/ikhmake.rc, results/ikh/ikhmake-*.  Last line IKHMAKE_DONE rc=N
# ESTIMATE (UNMEASURED): 20-45 min, like the other 10.2 builds.
set -u
D=/home/dan/clone-of-d/pancake-box/leads-test
. "$D/nb/nb_common.sh"
STAGE=ikhmake; RCNAME=ikhmake
IK=$D/ikh; RR=$R/ikh; mkdir -p "$RR"
BND=$IK/ikh27.bundle; HEADF=$IK/ikh27.head; WT=$D/ikhwt; B=$D/build-ikh-102; B10=$D/build-dev27
need_floor "$D"
busy && { say "ERROR box busy: not starting"; finish 3; }
[ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF"; finish 2; }
[ -f "$B10/CMakeCache.txt" ] || { say "ERROR no $B10/CMakeCache.txt (stage nbmake-dev27 first)"; finish 2; }
P102=${NB_P102:-$D/p24wt/bench/results/2026-12-02-arch/p102_make.sh}; [ -f "$P102" ] || { say "ERROR no $P102"; finish 2; }
cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
git bundle verify -q "$BND" > "$RR/ikhmake.verify.txt" 2>&1 || { say "ERROR bundle does not verify (a prerequisite commit is missing in $D/wt): $(tail -3 "$RR/ikhmake.verify.txt" | tr '\n' ' ')"; finish 2; }
git fetch -q -f "$BND" "refs/heads/port/v0227-inkling:refs/heads/ikh27" || { say "ERROR bundle fetch"; finish 2; }
[ "$(git rev-parse ikh27)" = "$(cat "$HEADF")" ] || { say "ERROR head $(git rev-parse ikh27) is not $(cat "$HEADF")"; finish 2; }
[ -d "$WT" ] || git worktree add -q --detach "../ikhwt" ikh27 || { say "ERROR worktree add"; finish 2; }
git -C "$WT" checkout -q -f --detach ikh27 || { say "ERROR checkout"; finish 2; }
git -C "$WT" log --oneline -1 | tee "$RR/ikhmake-head.txt"
grep -q -a -F "STRATA_INK_LOOKUP" "$WT/terminal/data/settings-register.json" || { say "ERROR the tree lacks STRATA_INK_LOOKUP"; finish 2; }
say "build start (10.2) $(date +%T)"; T0=$(date +%s)
SRC=$WT B=$B REFCACHE=$B10/CMakeCache.txt TAG=nbp102-ikh ALLOW_HEAD_DIFF=1 sh "$P102"; brc=$?
say "p102_make rc=$brc duration $(( $(date +%s) - T0 )) s"
IBIN=$(find "$B" -maxdepth 4 -name strata-inkling -type f 2>/dev/null | head -1)
[ -n "$IBIN" ] && [ -x "$IBIN" ] || { say "ERROR no strata-inkling in $B"; finish 1; }
mkdir -p "$D/bin"; DST=$D/bin/ink-ikh.bin; new=$(sha256sum "$IBIN" | cut -d' ' -f1)
[ -f "$DST" ] && [ "$(sha256sum "$DST" | cut -d' ' -f1)" != "$new" ] && cp "$DST" "$DST.prev-$(sha256sum "$DST" | cut -c1-8)"
cp "$IBIN" "$DST.tmp.$$" && chmod +x "$DST.tmp.$$" && mv "$DST.tmp.$$" "$DST" || { say "ERROR copy"; finish 1; }
echo "$new  $DST" > "$R/ink_ikh_bin.sha256"; say "ink binary $DST sha256 $new"
RC=0
for s in "STRATA_INK_LOOKUP" "prompt-lookup drafts" "[ink-lookup] steps" "STRATA_INK_FAST_ATTN_SWA" "combination: bit-exact against the stock build = "; do
  if grep -q -a -F -- "$s" "$DST"; then say "proof string present: $s"; else say "MISSING proof string: $s"; RC=5; fi
done
T=$(find "$B" -name ink_lookup_test -type f 2>/dev/null | head -1)
if [ -n "$T" ]; then "$T" > "$RR/ikh_lookup_test.out" 2>&1; say "ink_lookup_test rc=$? : $(tail -1 "$RR/ikh_lookup_test.out")"; else say "ink_lookup_test not built (tests off or target missing): not a gate"; fi
LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ldd "$DST" 2>/dev/null | grep -E "libamdhip64|libhsa-runtime64" | sed 's/^/ldd: /' | tee -a "$NR/$STAGE.log"
echo "IKHMAKE_DONE rc=$RC"; finish $RC
