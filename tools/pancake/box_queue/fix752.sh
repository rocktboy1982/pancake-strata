#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
F=$D/pipwt/tools/pancake/replay_turns.py
grep -n '}\[a.synthetic\]' $F
sed -i 's/}\[a\.synthetic\]/}.get(a.synthetic, "synthetic " + str(a.synthetic))/' $F
grep -n 'a.synthetic' $F | head -5 | cut -c1-140
python3 - <<'PY'
import ast
f = '/home/dan/clone-of-d/pancake-box/leads-test/pipwt/tools/pancake/replay_turns.py'
ast.parse(open(f).read()); print('syntax ok')
PY
git -C $D/pipwt diff --stat | tail -2
rm -f $D/state/s752.failed; ls $D/state | grep s752 || echo "s752 marker removed"
