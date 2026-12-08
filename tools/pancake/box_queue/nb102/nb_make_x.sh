#!/bin/sh
# nb_make_x.sh = nb102/nb_make.sh adapted by the box-queue agent 2026-12-06 for KIND pf27|kn27 (dev-v0227 + one commit): ONE stage = bundle sync ($D/nb/KIND.bundle + KIND.head, thin bundle on top of the commits the box has) + the 10.2 build of nb_make.sh 102
#   with REFCACHE = $D/build-dev27/CMakeCache.txt (so the options equal build-dev27-102) + proof strings + tuning folder + nb_env_x.sh.  nb_make.sh is untouched.  Writes results/nbmake-KIND-102.rc (the rd_run gate).
# nb102 PATCH (vs nb/nb_make.sh): (1) 'up27 102' is allowed = the STOCK v0.2.27 tree built on ROCm 10.2 with REFCACHE = the 10.0 stock sibling build-up27/CMakeCache.txt (as pos27/dev27); (2) the packaged tuning folder is also
#   copied for the STOCK 10.2 build (its OWN table: the tag's terminal/tools/hip/gfx1100-hipblaslt-100500.txt = 32 rows, the stock engine loads it from <exe dir>/tuning/ itself) and the row count is recorded in the NB_USABLE line;
# (3) nb_common / nb_env come from nb102.  Everything else is the original.
# nb_make.sh KIND [102]   (stages nbmake-up27 nbmake-pos27 nbmake-dev27 nbmake-pos27-102 nbmake-dev27-102)   PC-written 2026-12-05, NOT RUN on the box.
#   KIND pos27 = origin/positives-v0227 (FINAL positives)   dev27 = origin/dev-v0227   up27 = upstream tag v0.2.27 (stock control; ref of the pos27 bundle)
#   no 102: worktree $D/KINDwt from the PC-made thin bundle ($D/nb/pos27.bundle | dev27.bundle, head sha in $D/nb/KIND.head), build in $D/build-KIND with the recipe of d24make / pos4make:
#           sh $D/build4.sh $D/KINDwt $D/build-KIND ON      (ROCm core-10.0, HIP gfx1100 Release, tests ON)
#   102   : the SAME tree built against ROCm core-10.2 into $D/build-KIND-102 with the recipe of tpmake: p102_make.sh (every STRATA_* option of the 10.0 sibling's CMakeCache is copied: REFCACHE=
#           $D/build-KIND/CMakeCache.txt, so the two builds differ only in ROCm; purity gate rc 4, ldd gate rc 5) and, for the table arms, the packaged tuning folder $B/tuning/ (tpmake step).
# Own dirs only: KINDwt, build-KIND[-102], branch nbKIND in $D/wt (a ref, no checkout there), results/nbmake-TAG.*; the old worktrees and builds are never touched.
# Guards (rc 2 refusal, rc 3 disk/busy): inputs present, bundle verifies, head = KIND.head, FREE DISK >= 25 GiB (NB_FLOOR_GIB) on $D BEFORE the build (refuses below), box not busy.
# Results: results/nbmake-TAG.{rc,head.txt,sha256,targets.txt,failed-targets.txt}, results/nb/nbmake-TAG.log, $B/{configure,build}.log.  Last lines:  NB_USABLE tag=T strata=ok|FAIL inkling=ok|n/a|FAIL proof=ok|FAIL ldd=ok|FAIL tuning=...   NBMAKE_DONE rc=N
# rc 0 only when the main binary is USABLE (built, proof strings right, libs from the right ROCm); a failing host-test target is named in targets.txt and does not block the screens (nbtest judges the tests).
# ESTIMATES (not measured; the reference points are q20r2make 2m39s QUOTED, p27 package 25-60 min for two full trees): each full build 15-45 min, each 10.2 variant 20-45 min (tpmake estimate).
set -u
. "${NB_N:-${NB_D:-/home/dan/clone-of-d/pancake-box/leads-test}/nb102}/nb_common.sh"
KIND=${1:-}; V=${2:-}
case "$KIND" in pf27|kn27) ;; *) echo "usage: nb_make_x.sh pf27|kn27"; exit 2;; esac
V=102   # nb_make_x: only the 10.2 build, sync + build in one stage
# nb102: the stock 10.2 build IS planned now (owner 2026-12-05: every test on 10.2)
TAG=$KIND; [ "$V" = 102 ] && TAG=$KIND-102
STAGE=nbmake-$TAG; RCNAME=$STAGE
case "$KIND" in
  pf27)  BND=$D/nb/pf27.bundle; REF=refs/heads/port/v0227-prefill; BR=nbpf27; HEADF=$D/nb/pf27.head;;
  kn27)  BND=$D/nb/kn27.bundle; REF=refs/heads/port/v0227-kernels; BR=nbkn27; HEADF=$D/nb/kn27.head;;
  pos27) BND=$N/pos27.bundle; REF=refs/nbtmp/pos27; BR=nbpos27; HEADF=$N/pos27.head;;
  up27)  BND=$N/pos27.bundle; REF=refs/nbtmp/up27;  BR=nbup27;  HEADF=$N/up27.head;;
  dev27) BND=$N/dev27.bundle; REF=refs/nbtmp/dev27; BR=nbdev27; HEADF=$N/dev27.head;;
esac
WT=$D/${KIND}wt; B=$D/build-$TAG; B10=$D/build-dev27   # nb_make_x: REFCACHE = the dev27 10.0 cache (same options: pf27 / kn27 are dev-v0227 + one commit)
HEADTXT=$R/nbmake-$TAG-head.txt
need_floor "$D"
busy && { say "ERROR box busy (engine / test / tuner running): not starting"; finish 3; }
{   # ---- sync from the PC-made bundle (nb_make_x: the 10.0 build of nb_make.sh is not made; the 10.2 build copies the options of build-dev27)
  [ -f "$BND" ] && [ -f "$HEADF" ] || { say "ERROR no $BND or $HEADF (bundle_make.sh output must be copied to $N first)"; finish 2; }
  cd "$D/wt" || { say "ERROR no $D/wt"; finish 2; }
  git bundle verify -q "$BND" > "$NR/$STAGE.verify.txt" 2>&1 || { say "ERROR bundle does not verify (a prerequisite commit is missing in $D/wt?): $(tail -3 "$NR/$STAGE.verify.txt" | tr '\n' ' ')"; finish 2; }
  git fetch -q -f "$BND" "$REF:refs/heads/$BR" || { say "ERROR bundle fetch"; finish 2; }
  [ "$(git rev-parse "$BR")" = "$(cat "$HEADF")" ] || { say "ERROR head of $BR $(git rev-parse "$BR") is not $(cat "$HEADF") ($HEADF)"; finish 2; }
  [ -d "$WT" ] || git worktree add -q --detach "../${KIND}wt" "$BR" || { say "ERROR worktree add $WT"; finish 2; }
  git -C "$WT" checkout -q -f --detach "$BR" || { say "ERROR checkout"; finish 2; }
  git -C "$WT" log --oneline -1 | tee "$HEADTXT"
  case "$KIND" in
    pf27) grep -q -a -F "STRATA_Q36_FA_FAST" "$WT/terminal/data/settings-register.json" || { say "ERROR the pf27 tree lacks STRATA_Q36_FA_FAST (register)"; finish 2; };;
    kn27) grep -q -a -F "STRATA_HIP_RAW_BUFFER_WEIGHTS" "$WT/terminal/data/settings-register.json" || { say "ERROR the kn27 tree lacks STRATA_HIP_RAW_BUFFER_WEIGHTS (register)"; finish 2; };;
    pos27) grep -q -a -F "STRATA_ADAPT_COST_GUARD" "$WT/terminal/data/settings-register.json" || { say "ERROR the pos27 tree lacks the positives switches (register)"; finish 2; };;
    up27)  grep -q -a -F "STRATA_ADAPT_COST_GUARD" "$WT/terminal/data/settings-register.json" && { say "ERROR the stock tree has the positives switches"; finish 2; };;
  esac
}
{
  [ "$(cat "$R/nbmake-dev27.rc" 2>/dev/null)" = 0 ] || { say "ERROR the 10.0 dev27 build (nbmake-dev27) is not rc 0 (its CMakeCache gives the options)"; finish 2; }
  [ -f "$B10/CMakeCache.txt" ] && [ -d "$WT/engine" ] || { say "ERROR no $B10/CMakeCache.txt or $WT/engine"; finish 2; }
  P102=${NB_P102:-$D/p24wt/bench/results/2026-12-02-arch/p102_make.sh}
  [ -f "$P102" ] || { say "ERROR no $P102"; finish 2; }
  git -C "$WT" log --oneline -1 | tee "$HEADTXT"
  say "build start (10.2) $(date +%T)"; T0=$(date +%s)
  SRC=$WT B=$B REFCACHE=$B10/CMakeCache.txt TAG=nbp102-$TAG ALLOW_HEAD_DIFF=1 sh "$P102"; brc=$?
  say "p102_make rc=$brc duration $(( $(date +%s) - T0 )) s"
}
# ---- per-target rc + failed targets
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
# ---- proof strings of the binary + libs
PRF=FAIL; LDD=ok; TUN=n/a
if [ $STR = ok ]; then
  sha256sum "$B/strata" | tee "$R/nbmake-$TAG.sha256"; ls -l --time-style=+%F_%T "$B/strata" | cut -c1-120
  case "$KIND" in
    pos27) grep -q -a -F "STRATA_ADAPT_COST_GUARD" "$B/strata" && PRF=ok;;
    up27)  grep -q -a -F "STRATA_ADAPT_COST_GUARD" "$B/strata" || PRF=ok;;
    pf27) grep -q -a -F "STRATA_Q36_FA_FAST" "$B/strata" && grep -q -a -F "STRATA_DECODE_COPY_BATCH" "$B/strata" && PRF=ok;;
    kn27) grep -q -a -F "STRATA_HIP_RAW_BUFFER_WEIGHTS" "$B/strata" && PRF=ok;;
    dev27) grep -q -a -F "STRATA_Q36_FA" "$B/strata" && grep -q -a -F "STRATA_DECODE_COPY_BATCH" "$B/strata" && PRF=ok;;
  esac
  if [ "$V" != 102 ] && [ "${NB_SKIP_LDD:-0}" != 1 ]; then
    LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ldd "$B/strata" > "$R/nbmake-$TAG-ldd.txt" 2>&1
    for lib in libamdhip64 libhipblaslt libhsa-runtime64; do
      line=$(grep "$lib" "$R/nbmake-$TAG-ldd.txt" | head -1); [ -n "$line" ] || continue
      rp=$(readlink -f "$(echo "$line" | awk '{print $3}')" 2>/dev/null)
      case "$rp" in /opt/rocm/core-10.0/*) echo "ldd OK $lib -> $rp";; *) echo "ldd WRONG $lib -> $rp (not core-10.0 with the default path)"; LDD=FAIL;; esac
    done
  fi
  if [ "$V" = 102 ]; then
    H=$WT/terminal/tools/hip; mkdir -p "$B/tuning"
    cp "$H"/gfx1100-hipblaslt-*.txt "$B/tuning/" 2>/dev/null
    ls "$B/tuning" | tee "$R/nbmake-$TAG-tuning-ls.txt"
    if [ -f "$B/tuning/gfx1100-hipblaslt-100500.txt" ]; then TUN="ok($(ls "$B/tuning" | wc -l | tr -d ' ') files, blob $(git -C "$WT" hash-object "$H/gfx1100-hipblaslt-100500.txt" | cut -c1-9); the old promotion screen expected 2b4e6129d)"
    elif [ "$KIND" = pos27 ]; then TUN=FAIL; else TUN="none(not needed)"; fi
    # nb102: stock = its own packaged table (blob / rows recorded, never replaced by ours); dev27 = the positives table
    if false; then
      if [ -f "$B/tuning/gfx1100-hipblaslt-100500.txt" ]; then TUN="ok(STOCK table, $(grep -v '^#' "$B/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V) rows, blob $(git -C "$WT" hash-object "$H/gfx1100-hipblaslt-100500.txt" | cut -c1-9))"; else TUN=FAIL; fi
    elif [ -f "$B/tuning/gfx1100-hipblaslt-100500.txt" ]; then TUN="$TUN rows=$(grep -v '^#' "$B/tuning/gfx1100-hipblaslt-100500.txt" | grep -vc TUNING_V)"; fi
  fi
fi
USABLE=0; [ $STR = ok ] && [ $PRF = ok ] && [ $LDD = ok ] && [ "$ING" != FAIL ] && { [ "$TUN" != FAIL ]; } && USABLE=1
echo "NB_USABLE tag=$TAG strata=$STR inkling=$ING proof=$PRF ldd=$LDD tuning=$TUN usable=$USABLE" | tee -a "$NR/$STAGE.log"
f=$(free_gib "$D"); say "free disk after the build: ${f:-?} GiB (floor $FLOOR)"
if [ $USABLE = 1 ]; then
  sh "$N/nb_env_x.sh" "$TAG" || say "WARN env file not written (nb_env.sh rc $?)"
  echo "NBMAKE_DONE rc=0"; finish 0
fi
echo "NBMAKE_DONE rc=1"; finish 1
