#!/bin/sh
# envs_archive.sh: move the OLD box env files that name ROCm core-10.0 into $D/envs-old-10.0/ (with a manifest), so no stage can source them by accident.
#   sh envs_archive.sh            DRY RUN (default): lists what would move and what is kept; changes nothing
#   sh envs_archive.sh --apply    moves the files (mv, same filesystem), writes $D/envs-old-10.0/MANIFEST.txt (name, cksum, size, date)
#   sh envs_archive.sh --undo     DRY RUN of the undo; with --apply it moves every manifest entry back (never overwrites a file that exists)
# Files that are NEVER moved: env-*-102.sh and env-hl102*.sh (the ROCm 10.2 family); any file named by a PENDING stage line in $D/stages.txt
# (listed as KEEP-QUEUED: the coordinator decides); the files in envs-old-10.0 itself.  If stages.txt cannot be read, --apply refuses (ENVS_NO_STAGES=1 overrides).
# Only env-*.sh directly in $D are looked at.  Environment: D (default /home/dan/clone-of-d/pancake-box/leads-test), STAGES (default $D/stages.txt).
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
STAGES=${STAGES:-$D/stages.txt}
ARC=$D/envs-old-10.0
MAN=$ARC/MANIFEST.txt
APPLY=0; UNDO=0
for a in "$@"; do case $a in --apply) APPLY=1;; --undo) UNDO=1;; *) echo "usage: envs_archive.sh [--apply] [--undo]"; exit 2;; esac; done
[ -d "$D" ] || { echo "RESULT FAIL no such directory $D"; exit 2; }
cd "$D" || exit 2

if [ $UNDO = 1 ]; then
  [ -f "$MAN" ] || { echo "RESULT FAIL no manifest $MAN"; exit 1; }
  n=0; bad=0
  while IFS='	' read -r name ck size when; do
    case $name in ''|'#'*) continue;; esac
    if [ -e "$D/$name" ]; then echo "SKIP $name: exists in $D already"; bad=$((bad+1)); continue; fi
    [ -f "$ARC/$name" ] || { echo "SKIP $name: not in the archive"; bad=$((bad+1)); continue; }
    if [ $APPLY = 1 ]; then mv "$ARC/$name" "$D/$name" && echo "RESTORED $name" || bad=$((bad+1)); else echo "WOULD-RESTORE $name"; fi
    n=$((n+1))
  done < "$MAN"
  [ $APPLY = 1 ] && echo "RESULT UNDO restored=$n problems=$bad" || echo "RESULT UNDO-DRYRUN would_restore=$n problems=$bad (add --apply)"
  [ $bad = 0 ]; exit $?
fi

have_stages=1; [ -r "$STAGES" ] || have_stages=0
[ $have_stages = 0 ] && echo "WARN cannot read $STAGES: the queue cannot be checked"
n=0; keep=0; q=0
list=
for f in "$D"/env-*.sh; do
  [ -f "$f" ] || continue
  b=${f##*/}
  case $b in env-*-102.sh|env-hl102*.sh) continue;; esac
  grep -q 'core-10\.0' "$f" || continue
  if [ $have_stages = 1 ] && grep -v '^#' "$STAGES" | grep -q -F "$b"; then
    echo "KEEP-QUEUED $b (named by a stage line in stages.txt)"; q=$((q+1)); continue
  fi
  list="$list $b"; n=$((n+1))
  echo "WOULD-MOVE $b  ($(grep -c 'core-10\.0' "$f") core-10.0 lines)"
done
[ -n "$list" ] || echo "nothing to move"
if [ $APPLY = 0 ]; then echo "RESULT DRYRUN would_move=$n keep_queued=$q (add --apply)"; exit 0; fi
if [ $have_stages = 0 ] && [ "${ENVS_NO_STAGES:-0}" != 1 ]; then echo "RESULT FAIL refuse: stages.txt unreadable (ENVS_NO_STAGES=1 to override)"; exit 1; fi
[ -e "$ARC" ] && [ ! -d "$ARC" ] && { echo "RESULT FAIL $ARC exists and is not a directory"; exit 1; }
mkdir -p "$ARC" || { echo "RESULT FAIL cannot create $ARC"; exit 1; }
[ -f "$MAN" ] || printf '# name\tcksum\tsize\tdate (moved %s)\n' "$(date +%F_%T)" > "$MAN"
moved=0
for b in $list; do
  [ -e "$ARC/$b" ] && { echo "SKIP $b: already in the archive"; continue; }
  set -- $(cksum "$D/$b"); ck=$1; size=$2
  printf '%s\t%s\t%s\t%s\n' "$b" "$ck" "$size" "$(date +%F_%T)" >> "$MAN"
  mv "$D/$b" "$ARC/$b" && { echo "MOVED $b"; moved=$((moved+1)); }
done
echo "RESULT APPLIED moved=$moved keep_queued=$q manifest=$MAN (undo: sh envs_archive.sh --undo --apply)"
