D=/home/dan/clone-of-d/pancake-box/leads-test
find $D -maxdepth 5 -name '*q36*.json' -not -path '*/build*' 2>/dev/null | head
find $D -maxdepth 5 -name '*qwen36*' -not -path '*/build*' 2>/dev/null | head
head -c 1500 $D/results/s500.stdout
echo; python3 - <<'PY'
import json
rows=[json.loads(l) for l in open('/home/dan/clone-of-d/pancake-box/leads-test/results/s500.jsonl') if l.strip()]
print(len(rows)); print(json.dumps(rows[0])[:900])
PY
which curl wget aria2c sha256sum ionice; curl -sI -m 10 https://huggingface.co | head -1
cat /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/*.done
nproc; cat $D/state-q20/ret.ok | head -2
