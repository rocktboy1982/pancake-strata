#!/bin/sh
# cleanup1.sh: delete OUR finished build trees and worktrees under leads-test (only when no undone stage mentions them); report GB freed
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
before=$(df -k --output=avail /home/dan/clone-of-d | tail -1)
undone() { python3 - "$1" <<'PY'
import os, sys
d = '/home/dan/clone-of-d/pancake-box/leads-test'
done = set(f.rsplit('.', 1)[0] for f in os.listdir(d + '/state'))
hit = []
for l in open(d + '/stages.txt').read().splitlines():
    n = l.split('|')[0]
    if n and not n.startswith('#') and n not in done and sys.argv[1] in l: hit.append(n)
print(' '.join(hit))
PY
}
for pair in "build-def defwt" "build-oldwins owwt"; do
  set -- $pair
  for name in $1 $2; do
    u=$(undone $name)
    if [ -n "$u" ]; then echo "KEEP $name: used by undone stages: $u"; continue; fi
    if [ -d "$D/$name" ]; then
      s=$(du -s --block-size=1M $D/$name | cut -f1)
      if [ "$name" = "$2" ]; then git -C $D/wt worktree remove --force ../$name 2>&1 | head -1; fi
      [ -d "$D/$name" ] && rm -rf "$D/$name"
      echo "DELETED $name ($s MB)"
    fi
  done
done
for f in $D/results/*orphan* $D/results/*.orphan-*; do [ -e "$f" ] && { s=$(du -s --block-size=1M $f | cut -f1); rm -rf "$f"; echo "DELETED $(basename $f) ($s MB)"; }; done
git -C $D/wt worktree prune
after=$(df -k --output=avail /home/dan/clone-of-d | tail -1)
echo "freed $(( (after-before)/1024 )) MB; free now $(df -h /home/dan/clone-of-d | tail -1 | awk '{print $4}')"
