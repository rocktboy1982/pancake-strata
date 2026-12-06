D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
python3 - <<'PY'
import json
for p in ("pf27wt/bench/tasks/default.json", "gates-iq3s/repo-history.json"):
    try:
        d = json.load(open(p))
    except Exception as e:
        print(p, "ERR", e); continue
    t = d["tasks"] if isinstance(d, dict) and "tasks" in d else d
    L = []
    for x in t:
        s = json.dumps(x.get("messages") or x.get("prompt") or x)
        L.append(len(s))
    L.sort()
    print(p, "tasks", len(t), "chars min/med/max", L[0], L[len(L)//2], L[-1], "keys", list(t[0].keys())[:10])
PY
echo "== ft stage time for q36 d1 / o"; grep -E 'ft-q36|ft-q36o' run.log | tail -4
