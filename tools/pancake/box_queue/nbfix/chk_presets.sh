#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for s in 1472-q36kv-conf-q6 1473-q36kv-conf-orn 1471-q36kv-conf-q4 1470-q36pf-screen-ornith 1471-q36pf-screen-qwen; do
  f=$D/pos27wt/bench/specs/$s.json; [ -f $f ] || f=$D/q36kv/$s.json; [ -f $f ] || f=$(ls $D/*/bench/specs/$s.json 2>/dev/null | head -1)
  echo "== $s ($f)"; [ -f "$f" ] && python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print('base:',d.get('base'))" "$f"
done
ls $D/p24wt/configs/pancake | head -30
ls $D/pos27wt/configs/pancake | grep -i -E 'q36|ornith|qwen36' | head
