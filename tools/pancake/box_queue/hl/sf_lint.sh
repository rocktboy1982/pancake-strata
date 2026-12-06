D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
T=$(mktemp -d /tmp/sflint.XXXXXX)
cp pf27/specs/1916-pf27-cmp-ornith.json pf27/specs/1917-pf27-cmp-q36.json $T/
echo "== spec_lint (pf27wt)"; (cd pf27wt && python3 tools/pancake/spec_lint.py --dir $T; echo "rc=$?")
echo "== spec_lint ORIGINAL (backups)"; T2=$(mktemp -d /tmp/sflint.XXXXXX); cp pf27/specs/1916-pf27-cmp-ornith.json.bak-regex1207 $T2/1916-pf27-cmp-ornith.json; cp pf27/specs/1917-pf27-cmp-q36.json.bak-regex1207 $T2/1917-pf27-cmp-q36.json; (cd pf27wt && python3 tools/pancake/spec_lint.py --dir $T2; echo "rc=$?")
echo "== pf_stage"
for s in pf27cmpo pf27cmpq; do L=$(grep "^$s|" stages.txt); sh pf/pf_stage.sh --line "$L" -v; echo "rc=$?"; done
rm -rf $T $T2
