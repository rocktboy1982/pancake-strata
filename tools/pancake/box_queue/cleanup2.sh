#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
python3 - <<'PY'
import os, re
d = '/home/dan/clone-of-d/pancake-box/leads-test'
done = set(f.rsplit('.', 1)[0] for f in os.listdir(d + '/state'))
hit = [l.split('|')[0] for l in open(d + '/stages.txt').read().splitlines() if l and not l.startswith('#') and l.split('|')[0] not in done and re.search(r'build-def([^a-z]|$)', l)]
print('undone stages using build-def exactly:', hit)
open(d + '/tmp/builddef.ok', 'w').write('1' if not hit else '0')
PY
if [ "$(cat $D/tmp/builddef.ok)" = 1 ]; then s=$(du -s --block-size=1M build-def | cut -f1); rm -rf build-def; echo "DELETED build-def ($s MB)"; fi
df -h /home/dan/clone-of-d | tail -1
