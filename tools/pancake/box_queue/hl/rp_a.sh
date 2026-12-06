#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== ft_plan.py q36 proof lines"; grep -n 'q36: tier\|q36: \.\*tensors' ft/ft_plan.py | cut -c1-220
echo "== other files with that proof"; grep -rl 'q36: tier' --include=*.py --include=*.sh --include=*.json ft pf s1 q36pf q36kv tfa results/ft-spec bq27 2>/dev/null | head -20
echo "== diff ft_run live vs lean"; diff ft/ft_run.sh pf/lean/ft_run.sh >/dev/null && echo same || echo DIFFERENT
echo "== p1 proofs"
python3 - <<'PY'
import json
s=json.load(open("results/ft-spec/ft-q36-p1.json"))
for a,v in s["proof"].items(): print(a, v)
for a,v in s["arms"].items(): print(a, v.get("env"), v.get("args"))
PY
echo "== p1 logs"
for a in chunk4096 chunk1024 ckpt2k ckpt8k pswaps0 pswaps512; do echo "== $a"; grep -a "engine started" results/ft-logs/q36-p1-$a.log | tail -1 | cut -c40-400 | sed 's#/home/dan/clone-of-d/##g'; grep -a "GDN checkpoints\|context 131072" results/ft-logs/q36-p1-$a.log | cut -c1-230; done
