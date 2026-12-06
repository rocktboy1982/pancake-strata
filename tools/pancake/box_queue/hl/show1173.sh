python3 - <<'PY'
import json
d=json.load(open('/home/dan/clone-of-d/pancake-box/leads-test/hl/1173-hl-t1-r102-libs.json'))
for k in d:
    if k not in ('arms','proof','note'): print(k, json.dumps(d[k])[:400])
print(json.dumps(d['arms']['a102-table'].get('args')))
PY
