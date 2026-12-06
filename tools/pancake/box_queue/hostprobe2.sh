#!/bin/sh
# hostprobe2.sh: host_probe.sh once idle and once DURING a decode request, with its own server (the harness' stock config); outputs in results/commkit/
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/results/commkit; mkdir -p $O
K=$D/pawt/tools/pancake/comm_kit
PY=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; [ -x "$PY" ] || PY=python3
CFG=$D/results/s520/base.json
cd $D/pawt || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
cat /sys/block/nvme0n1/queue/read_ahead_kb > $O/read_ahead_kb.txt
bash $K/host_probe.sh 10 > $O/host_probe-idle.tsv 2>$O/host_probe-idle.err; echo "idle probe rc=$?"
nohup setsid $PY terminal/serve/server.py --engine strata --config $CFG --port 8080 > $O/hp-server.log 2>&1 &
SRV=$!
t=0; until grep -q "ready: http" $O/hp-server.log 2>/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 900 ] && { echo "ERROR not ready"; kill -TERM $SRV; exit 1; }; kill -0 $SRV 2>/dev/null || { echo "ERROR died"; exit 1; }; done
echo "server ready after $t s"; sleep 5
$PY - <<'PYEOF' &
import json, urllib.request
body = json.dumps({"model": "x", "stream": True, "max_tokens": 700, "messages": [{"role": "user", "content": "Write a detailed explanation of how a hash map works, with an example in Python."}]}).encode()
req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
n = 0
with urllib.request.urlopen(req, timeout=300) as r:
    for line in r:
        n += 1
print("stream lines", n)
PYEOF
REQ=$!
sleep 2
bash $K/host_probe.sh 10 > $O/host_probe-decode.tsv 2>$O/host_probe-decode.err; echo "decode probe rc=$?"
wait $REQ
kill -TERM $SRV; sleep 8; kill -KILL $SRV 2>/dev/null; pkill -TERM -P $SRV 2>/dev/null
echo HOSTPROBE_DONE
