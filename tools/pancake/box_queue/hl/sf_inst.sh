D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
S=$D/pf27/specs
# guard: neither stage started or done
for s in pf27cmpo pf27cmpq; do
  for m in state/$s.done state/$s.failed state/$s.running results/$s.d results/$s.rc results/$s.stdout; do [ -e $m ] && { echo "ABORT: $m exists"; exit 3; }; done
  grep -a -q "START $s" run.log && { echo "ABORT: $s STARTed in run.log"; exit 3; }
done
ls state | grep -i "run\|cur" | head -3
for n in 1916-pf27-cmp-ornith 1917-pf27-cmp-q36; do
  [ -e $S/$n.json.bak-regex1207 ] && { echo "ABORT: backup exists $n"; exit 4; }
  cp -p $S/$n.json $S/$n.json.bak-regex1207 || exit 5
  cp $D/hl/sf-new-$n.json $S/$n.json.tmp-sf && mv $S/$n.json.tmp-sf $S/$n.json || exit 6
  echo "installed $n: $(sha1sum $S/$n.json | cut -c1-12) (backup $(sha1sum $S/$n.json.bak-regex1207 | cut -c1-12))"
done
grep -c "$(printf '\r')" $S/1916-pf27-cmp-ornith.json $S/1917-pf27-cmp-q36.json
python3 -I -c "import json;[json.load(open('$S/'+n+'.json')) for n in ('1916-pf27-cmp-ornith','1917-pf27-cmp-q36')];print('json ok')"
