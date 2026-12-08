#!/bin/sh
# rc_make2.sh  (stage nbmake-rc27b-102)  PC-written 2026-12-07 from rc_make.sh: REBUILD of the release candidate with L11 (STRATA_HIP_RAW_BUFFER_WEIGHTS) at head 4cf97b940 into the SAME dir build-rc27-102 (incremental).
# Differences to rc_make.sh: WANT = the new head; bundle/head files nb/rc27b.{bundle,head}; the old build must be exactly the 168f48919 binary (sha256 of results/nbmake-rc27-102.sha256) and its evidence files are copied to results/old168f48919/ first;
# results/nbmake-rc27-102.rc is set to 1 while this stage runs (later rcnr stages refuse a half-built tree) and back to 0 only at success, when nb/rc27.head is also set to the new sha (old copy: nb/rc27.head.168f48919);
# the register and binary proof also name STRATA_HIP_RAW_BUFFER_WEIGHTS.   Original header follows.
# ONE stage = bundle sync + the ROCm 10.2 build of the RELEASE CANDIDATE release/v0227-rc1 + harness patch + env file.  Pattern of nb102/nb_make_x.sh (sync + build in one stage, REFCACHE = the 10.0 positives
# build's CMakeCache so every STRATA_* option equals build-pos27-102; no 10.0 build is made: owner rule 'tests only on ROCm 10.2').  Nothing existing is edited: new tree $D/rc27wt, new build $D/build-rc27-102,
# new branch nbrc27 in $D/wt, new env file $D/env-rc27-102.sh.
# EXPECTED HEAD (fails loudly, rc 2, when anything else is in the bundle / head file / tree):
WANT=4cf97b9406045146c3474501dde03331fc2f70f4
# Steps: 1 inputs ($D/nb/rc27.bundle + rc27.head; head file = WANT) 2 bundle verify + fetch + rev-parse = WANT 3 worktree rc27wt, checkout, HEAD = WANT, register has the positives + the six ported switches
#        4 p102_make (SRC=rc27wt B=build-rc27-102 REFCACHE=build-pos27/CMakeCache.txt) 5 census: binary sha256, proof strings (the 6 ported switch names + COST_GUARD), tuning folder (73-row table of the tree), ldd under core-10.2
#        6 harness: harn102.py apply on rc27wt (P1 STRATA_ROCM_ROOT + P2 stale table; the committed positives harness), q36 preset copied from dev27wt when absent
#        7 env file env-rc27-102.sh = env-pos27-102.sh with pos27wt -> rc27wt, build-pos27-102 -> build-rc27-102 (first line 'nb_env.sh generated')  8 results/nbmake-rc27-102.rc (the gate of every later rc stage)
# Guards: free disk >= 25 GiB (the nb_common disk check), box not busy, never deletes.  Last lines: NB_USABLE tag=rc27-102 ... usable=N / NBMAKE_DONE rc=N.   ESTIMATE 3-5 min (MEASURED nbmake-pos27-102: p102_make 177 s).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
KIND=rc27; TAG=rc27-102; STAGE=nbmake-rc27b-102; RCNAME=$STAGE
BND=$D/nb/rc27b.bundle; HEADF=$D/nb/rc27b.head; REF=refs/nbtmp/rc27; BR=nbrc27
WT=$D/rc27wt; B=$D/build-$TAG; B10=$D/build-pos27
HEADTXT=$R/nbmake-$TAG-head.txt
need_floor "$D"
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }
[ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF (PC: git bundle; scp both to $D/nb/)"; finish 2; }
[ "$(tr -d ' \r\n' < "$HEADF")" = "$WANT" ] || { say "ERROR $HEADF holds '$(cat "$HEADF")', this stage verifies exactly $WANT"; finish 2; }
[ "$(cat "$R/nbmake-pos27.rc" 2>/dev/null)" = 0 ] && [ -f "$B10/CMakeCache.txt" ] || { say "ERROR the 10.0 positives build ($B10/CMakeCache.txt, nbmake-pos27 rc 0) is the option reference and is missing"; finish 2; }
cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
git bundle verify -q "$BND" > "$NR/$STAGE.verify.txt" 2>&1 || { say "ERROR bundle does not verify (a prerequisite commit is missing in $D/wt?): $(tail -3 "$NR/$STAGE.verify.txt" | tr '\n' ' ')"; finish 2; }
git fetch -q -f "$BND" "$REF:refs/heads/$BR" || { say "ERROR bundle fetch"; finish 2; }
[ "$(git rev-parse "$BR")" = "$WANT" ] || { say "ERROR head of $BR is $(git rev-parse "$BR"), expected $WANT"; finish 2; }
[ -d "$WT" ] || git worktree add -q --detach "../rc27wt" "$BR" || { say "ERROR worktree add $WT"; finish 2; }
git -C "$WT" checkout -q -f --detach "$BR" || { say "ERROR checkout"; finish 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$WANT" ] || { say "ERROR HEAD of $WT is $(git -C "$WT" rev-parse HEAD), expected $WANT"; finish 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { say "ERROR $WT has tracked modifications after checkout"; finish 2; }
git -C "$WT" log --oneline -1 | tee "$HEADTXT"; echo "tree $(git -C "$WT" rev-parse 'HEAD^{tree}')" | tee -a "$HEADTXT"
for s in STRATA_HIP_RAW_BUFFER_WEIGHTS STRATA_ADAPT_COST_GUARD STRATA_Q36_PF_GROUPED STRATA_Q36_REQUANT_DOWN STRATA_Q36_ATT_GROUPED STRATA_Q36_FA STRATA_Q36_FA_HEAVY_FIRST STRATA_Q36_FA_FAST; do
  grep -q -a -F "$s" "$WT/terminal/data/settings-register.json" || { say "ERROR the rc27 tree lacks $s (register)"; finish 2; }
done
[ -f "$B10/CMakeCache.txt" ] && [ -d "$WT/engine" ] || { say "ERROR no $B10/CMakeCache.txt or $WT/engine"; finish 2; }
P102=${NB_P102:-$D/p24wt/bench/results/2026-12-02-arch/p102_make.sh}
[ -f "$P102" ] || { say "ERROR no $P102"; finish 2; }
if [ -e "$B/strata" ]; then   # rebuild in place: only on top of the 168f48919 build recorded by nbmake-rc27-102
  OLDSHA=$(cut -d' ' -f1 "$R/nbmake-rc27-102.sha256" 2>/dev/null); NOWSHA=$(sha256sum "$B/strata" | cut -d' ' -f1)
  [ -n "$OLDSHA" ] && [ "$OLDSHA" = "$NOWSHA" ] || { say "ERROR $B/strata ($NOWSHA) is not the 168f48919 build recorded in $R/nbmake-rc27-102.sha256 ($OLDSHA): refusing to rebuild over it"; finish 2; }
  mkdir -p "$R/old168f48919"; for f in "$R"/nbmake-rc27-102* "$R"/nbp102-rc27-102* "$NR"/nbmake-rc27-102* ; do [ -f "$f" ] && [ ! -e "$R/old168f48919/$(basename "$f")" ] && cp -p "$f" "$R/old168f48919/"; done
  cp -p "$B/build.log" "$R/old168f48919/build.log" 2>/dev/null; cp -p "$D/nb/rc27.head" "$R/old168f48919/rc27.head" 2>/dev/null
  say "old build $OLDSHA = 168f48919: evidence copied to $R/old168f48919"
fi
echo 1 > "$R/nbmake-rc27-102.rc"   # in progress / not verified: the rcnr stages gate on 0
say "build start (10.2) $(date +%T)"; T0=$(date +%s)
SRC=$WT B=$B REFCACHE=$B10/CMakeCache.txt TAG=nbp102-$TAG ALLOW_HEAD_DIFF=1 sh "$P102"; brc=$?
say "p102_make rc=$brc duration $(( $(date +%s) - T0 )) s"
grep -E "^FAILED" "$B/build.log" 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -60 > "$R/nbmake-$TAG-failed-targets.txt"
say "failed targets: $(wc -l < "$R/nbmake-$TAG-failed-targets.txt" | tr -d ' ')"; cat "$R/nbmake-$TAG-failed-targets.txt"
: > "$R/nbmake-$TAG-targets.txt"
STR=fail; ING=n/a
[ -x "$B/strata" ] && STR=ok
echo "target=strata rc=$([ $STR = ok ] && echo 0 || echo 1) artifact=$B/strata" >> "$R/nbmake-$TAG-targets.txt"
if grep -q -a "strata-inkling" "$B/build.ninja" 2>/dev/null; then
  IBIN=$(find "$B" -maxdepth 4 -name strata-inkling -type f 2>/dev/null | head -1)
  if [ -n "$IBIN" ] && [ -x "$IBIN" ]; then ING=ok; echo "target=strata-inkling rc=0 artifact=$IBIN" >> "$R/nbmake-$TAG-targets.txt"; else ING=FAIL; echo "target=strata-inkling rc=1 artifact=missing" >> "$R/nbmake-$TAG-targets.txt"; fi
else echo "target=strata-inkling rc=n/a (no such target in build.ninja)" >> "$R/nbmake-$TAG-targets.txt"; fi
echo "target=ALL rc=$brc failed_targets=$(wc -l < "$R/nbmake-$TAG-failed-targets.txt" | tr -d ' ')" >> "$R/nbmake-$TAG-targets.txt"
cat "$R/nbmake-$TAG-targets.txt"
PRF=FAIL; LDD=ok; TUN=FAIL; HRN=FAIL
if [ $STR = ok ]; then
  sha256sum "$B/strata" | tee "$R/nbmake-$TAG.sha256"; ls -l --time-style=+%F_%T "$B/strata" | cut -c1-120
  PRF=ok
  for s in STRATA_HIP_RAW_BUFFER_WEIGHTS STRATA_ADAPT_COST_GUARD STRATA_Q36_PF_GROUPED STRATA_Q36_REQUANT_DOWN STRATA_Q36_ATT_GROUPED STRATA_Q36_FA STRATA_Q36_FA_HEAVY_FIRST STRATA_Q36_FA_FAST; do
    grep -q -a -F "$s" "$B/strata" || { say "proof: $s missing in the rc binary"; PRF=FAIL; }
  done
  grep -q -a -F "STRATA_Q36_FA_LAZY" "$B/strata" && say "WARN proof: STRATA_Q36_FA_LAZY (left out by owner order) is a string of the rc binary"
  LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib ldd "$B/strata" > "$R/nbmake-$TAG-ldd.txt" 2>&1
  for lib in libamdhip64 libhipblaslt libhsa-runtime64; do
    line=$(grep "$lib" "$R/nbmake-$TAG-ldd.txt" | head -1); [ -n "$line" ] || continue
    rp=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
    case "$rp" in /opt/rocm/core-10.2/*) echo "ldd OK $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp (not core-10.2)"; LDD=FAIL;; esac
  done
  H=$WT/terminal/tools/hip; mkdir -p "$B/tuning"
  cp "$H"/gfx1100-hipblaslt-*.txt "$B/tuning/" 2>/dev/null
  ls "$B/tuning" | tee "$R/nbmake-$TAG-tuning-ls.txt"
  if [ -f "$B/tuning/gfx1100-hipblaslt-100500.txt" ]; then
    ROWS=$(grep -v '^#' "$B/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V)
    TUN="ok($ROWS rows, blob $(git -C "$WT" hash-object "$H/gfx1100-hipblaslt-100500.txt" | cut -c1-9))"
    [ "$ROWS" = 73 ] || { say "WARN the rc table has $ROWS rows (positives: 73)"; }
    cmp -s "$B/tuning/gfx1100-hipblaslt-100500.txt" "$D/build-pos27-102/tuning/gfx1100-hipblaslt-100500.txt" || say "WARN the rc table differs from build-pos27-102's table (not a like-for-like speed comparison)"
  fi
  # ---- harness (the committed positives harness gets the 10.2 patches, as pos27wt did in nbprep102) + q36 preset (box-side file, not in the branch)
  python3 "$D/nb102/harn102.py" apply --tree "$WT" && python3 "$D/nb102/harn102.py" check --tree "$WT" && HRN=ok || say "ERROR harn102 apply/check on $WT"
  P=configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
  if [ ! -f "$WT/$P" ]; then [ -f "$D/dev27wt/$P" ] && cat < "$D/dev27wt/$P" > "$WT/$P" && say "preset copied: $P" || { say "ERROR no preset $P"; HRN=FAIL; }; fi
fi
USABLE=0; [ $STR = ok ] && [ $PRF = ok ] && [ $LDD = ok ] && [ "$ING" != FAIL ] && [ "$TUN" != FAIL ] && [ $HRN = ok ] && USABLE=1
echo "NB_USABLE tag=$TAG strata=$STR inkling=$ING proof=$PRF ldd=$LDD tuning=$TUN harness=$HRN usable=$USABLE" | tee -a "$NR/$STAGE.log"
f=$(free_gib "$D"); say "free disk after the build: ${f:-?} GiB (floor $FLOOR)"
if [ $USABLE = 1 ]; then
  SRCF=$D/env-pos27-102.sh; OUTF=$D/env-$TAG.sh; TMPF=$OUTF.tmp.$$
  [ -f "$SRCF" ] || { say "ERROR no $SRCF"; finish 2; }
  { echo "# nb_env.sh generated $(date '+%F %T') for build-$TAG from env-pos27-102.sh (text substitution only; rc_make.sh)"
    sed -e "s#build-pos27-102#build-$TAG#g" -e "s#pos27wt#rc27wt#g" -e "s#env-pos27-102[.]sh#env-$TAG.sh#g" "$SRCF"; } > "$TMPF" || { rm -f "$TMPF"; say "ERROR env write"; finish 2; }
  if [ -f "$OUTF" ]; then head -1 "$OUTF" | grep -q '^# nb_env.sh generated' || { rm -f "$TMPF"; say "ERROR $OUTF exists and was not generated here"; finish 2; }; fi
  mv "$TMPF" "$OUTF" || { say "ERROR cannot write $OUTF"; finish 2; }
  grep -q "build-$TAG/strata" "$OUTF" && grep -q 'cd $D/rc27wt' "$OUTF" && ! grep -q 'pos27wt' "$OUTF" || { say "ERROR env file $OUTF still names pos27wt or lacks the rc names"; finish 2; }
  say "env file written: $OUTF"
  cp -p "$D/nb/rc27.head" "$D/nb/rc27.head.168f48919" 2>/dev/null; cat < "$HEADF" > "$D/nb/rc27.head.tmp" && mv "$D/nb/rc27.head.tmp" "$D/nb/rc27.head" || { say "ERROR cannot write nb/rc27.head"; finish 2; }
  [ "$(tr -d ' \r\n' < "$D/nb/rc27.head")" = "$WANT" ] || { say "ERROR nb/rc27.head != $WANT after the write"; finish 2; }
  echo 0 > "$R/nbmake-rc27-102.rc"; say "nb/rc27.head = $WANT; nbmake-rc27-102.rc = 0 (rebuilt tree)"
  echo "NBMAKE_DONE rc=0"; finish 0
fi
echo "NBMAKE_DONE rc=1"; finish 1
