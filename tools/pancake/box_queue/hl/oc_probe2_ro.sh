#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== opencode"; timeout 20 opencode --version 2>&1 | head -3; ls -l /snap/bin/opencode; 
echo "== opencode cfg structure (keys only, no values)"; ls -la $HOME/.config/opencode 2>&1 | head; 
python3 - <<'PY'
import json,os,glob
for p in glob.glob(os.path.expanduser('~/.config/opencode/*.json*')):
    try:
        d=json.load(open(p))
        print(p, sorted(d.keys()), 'providers:', sorted((d.get('provider') or {}).keys()))
    except Exception as e: print(p,'unparsed',e)
PY
echo "== opencode help"; timeout 20 opencode run --help 2>&1 | head -50
echo "== snap"; snap list 2>&1 | head -20
echo "== env-p24-102"; cat $D/env-p24-102.sh | sed -e 's/\(KEY\|TOKEN\|PASS[A-Z]*\)=.*/\1=<redacted>/' | head -40
echo "== models/packs"; ls /home/dan/clone-of-d/pancake-box 2>&1 | head -30
ls $D/packs $D/models 2>&1 | head -40
echo "== waiter"; ls $D | grep -i -E "wait|stage|queue|memfix|go$" | head -30
