#!/bin/sh
# d1r_test.sh: unit tests of d1r_base.py on stubs (sh / dash), temp dir only.  Needs ft_plan.py / ft_gen_specs.py next to this file (they generate the real q4-d1 lean spec).
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python3}
T=$(mktemp -d /tmp/d1rt.XXXXXX); trap 'rm -rf "$T"' EXIT
FAIL=0
has() { case "$OUT" in *"$1"*) echo "ok   $2";; *) echo "FAIL $2 (lacks '$1'): $OUT"; FAIL=1;; esac; }
hasnt() { case "$OUT" in *"$1"*) echo "FAIL $2 (has '$1'): $OUT"; FAIL=1;; *) echo "ok   $2";; esac; }
mkdir -p $T/R $T/q4d/gen $T/results/q4d $T/exe; printf 'stub-exe' > $T/exe/e1
EXE=$T/exe/e1; SHA=$("$PY" -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" $EXE)
printf '{"exe":"x","log":"y","a":1}' > $T/preset.json
PREREAD=1 PF_HERE=${PF_HERE:-$HERE/../pf} "$PY" $HERE/ft_gen_specs.py --slice q4-d1 --exe $EXE --out $T/R --log-dir $T/logs --q4-preset $T/preset.json --arms fastdec0,hcsplit0 > /dev/null || { echo "FAIL gen"; exit 1; }
cp $T/R/ft-q4-d1.json $T/spec.json
"$PY" -c "
import json;s=json.load(open('$T/spec.json'));print('arms',list(s['arms']))"
# source q4dnan (comparable) + q4dspec (capped K=3: NOT comparable)
"$PY" - $T $EXE <<'PYEOF'
import json, sys
T, exe = sys.argv[1:3]
open(T + "/q4d/gen/q4d-preset.json", "w").write('{"exe":"z","log":"w","a":1}')
nan = {"base": T + "/q4d/gen/q4d-preset.json", "cases": ["short", "edit", "longdec32k", "long64k"], "arms": {"s3stock": {"exe": exe, "config": {"qwen4_mtp_spec": 3}}}}
spec = {"base": T + "/q4d/gen/q4d-preset.json", "cases": ["short", "edit"], "arms": {"k3": {"exe": exe, "config": {"qwen4_mtp_spec": 4}, "args": {"--mtp-max-t": "3"}}}}
json.dump(nan, open(T + "/q4d/gen/1810-q4dnan.json", "w")); json.dump(spec, open(T + "/q4d/gen/1811-q4dspec.json", "w"))
PYEOF
for k in nan spec; do
  printf 'Q4D_HEADER kind=%s\nbinary=%s sha256=%s head=x\nspec=%s/q4d/gen/%s harness=h\nrocm=/opt/rocm/core-10.2 memlock_kb=1\n' $k $EXE $SHA $T $( [ $k = nan ] && echo 1810-q4dnan.json || echo 1811-q4dspec.json) > $T/results/q4d/q4d$k-20261206-130000.header
  : > $T/results/q4d/q4d$k-20261206-130000.engine.log
done
row() { printf '{"arm":"%s","clean":%s,"rows":[{"case":"short","decode_tps":%s},{"case":"short","decode_tps":%s},{"case":"edit","decode_tps":150.0},{"case":"edit","decode_tps":151.0},{"case":"longdec32k","decode_tps":70.0},{"case":"long64k","prompt_tps":2000.0}],"texts":{"short":"aa"}}\n' "$1" "$2" "$3" "$4"; }
{ row s3stock true 80.0 81.0; } > $T/results/q4d/q4dnan-20261206-130000.jsonl
{ row k3 true 90.0 91.0; row k3 true 92 93; } > $T/results/q4d/q4dspec-20261206-130000.jsonl
D1R_D=$T OUT=$("$PY" $HERE/d1r_base.py pick --spec $T/spec.json --full $T/full.json --meta $T/meta.json --d $T 2>&1)
has "FAIL q4dspec effective arm" "q4dspec K=3 (capped, --mtp-max-t 3) is NOT comparable"
has "PASS q4dnan effective arm" "q4dnan s3stock (stock K=3) is comparable"
has "D1R_BASE injected: base = q4dnan arm s3stock" "base injected from q4dnan"
"$PY" -c "
import json;s=json.load(open('$T/spec.json'));f=json.load(open('$T/full.json'))
assert 'base' not in s['arms'] and 'base' in f['arms'], 'arms'
assert s['compare']==[] and all(a!='base' for a in s['arms']), 'compare'
print('arms reduced', list(s['arms']), 'full', list(f['arms']))" ; [ $? = 0 ] && echo "ok   reduced spec has no base, full spec keeps it" || { echo FAIL reduced; FAIL=1; }
printf '{"arm":"fastdec0","clean":true,"rows":[{"case":"short","decode_tps":81.0}]}\n' > $T/own.jsonl
OUT=$("$PY" $HERE/d1r_base.py inject --meta $T/meta.json --jsonl $T/own.jsonl --out $T/joined.jsonl 2>&1)
has "D1R_INJECT 1 base start(s)" "inject printed provenance"
"$PY" -c "
import json
r=[json.loads(l) for l in open('$T/joined.jsonl')]
b=[x for x in r if x['arm']=='base']
assert len(r)==2 and len(b)==1 and 'injected_from' in b[0] and {x['case'] for x in b[0]['rows']}=={'short','edit','longdec32k'}, r
print('joined ok')" && echo "ok   joined jsonl = own + base rows restricted to the stage cases" || { echo FAIL joined; FAIL=1; }
# 2) non-finite event in the nan log -> own base kept
echo "x non-finite logits x" > $T/results/q4d/q4dnan-20261206-130000.engine.log
cp $T/R/ft-q4-d1.json $T/spec.json
OUT=$("$PY" $HERE/d1r_base.py pick --spec $T/spec.json --full $T/full2.json --meta $T/meta2.json --d $T 2>&1)
has "FAIL q4dnan non-finite" "non-finite source rejected"
has "D1R_BASE own" "no comparable source: own base start kept"
"$PY" -c "
import json;s=json.load(open('$T/spec.json'));assert 'base' in s['arms'] and next(iter(s['arms']))=='base'; print('spec unchanged')" && echo "ok   spec left unchanged (base arm kept)" || { echo FAIL keep; FAIL=1; }
OUT=$("$PY" $HERE/d1r_base.py inject --meta $T/meta2.json --jsonl $T/own.jsonl --out $T/joined2.jsonl 2>&1); has "D1R_INJECT none" "inject with no source = copy"
# 3) different exe sha -> rejected
echo > $T/results/q4d/q4dnan-20261206-130000.engine.log; printf 'other' > $T/exe/e1
cp $T/R/ft-q4-d1.json $T/spec.json
OUT=$("$PY" $HERE/d1r_base.py pick --spec $T/spec.json --full $T/full3.json --meta $T/meta3.json --d $T 2>&1); has "FAIL q4dnan exe sha256" "another executable rejected"
# 4) no sources yet
rm -rf $T/results/q4d/*; cp $T/R/ft-q4-d1.json $T/spec.json
OUT=$("$PY" $HERE/d1r_base.py pick --spec $T/spec.json --full $T/full4.json --meta $T/meta4.json --d $T 2>&1); has "no results/q4d/q4dspec" "no source yet: own base"
[ $FAIL = 0 ] && echo "D1R_TEST ok" || echo "D1R_TEST FAILED"; exit $FAIL
