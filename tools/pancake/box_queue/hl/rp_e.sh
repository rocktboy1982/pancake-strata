D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -n 1,39p s1/s1_run.sh | cut -c1-300
echo ====; sed -n 75,140p s1/s1_run.sh | cut -c1-260
echo ====; python3 -c "
import json;c=json.load(open('s1/cfg/s1q36res.json'));print(c['label'],c['arms'],c['cases'])"
grep -n "s1q36" s1/*.sh s1/*.py s1/*.txt 2>/dev/null | head -20 | cut -c1-250
