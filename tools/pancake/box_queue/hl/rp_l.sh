D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sh hl/ftq36b/ft_run.sh q36-d1b --check 2>&1 | tail -4 | cut -c1-250
python3 - <<'PY'
import json
s=json.load(open("results/ft-spec/ft-q36-d1b.json"))
for a in ("base","mtp3","cpu8"): print(a, s["proof"][a])
PY
sh hl/ftq36b/ft_run.sh q36-p1b --check 2>&1 | tail -2 | cut -c1-250
ls dev27wt/configs/pancake/qwen36* 
