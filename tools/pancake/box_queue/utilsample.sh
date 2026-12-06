#!/bin/sh
# utilsample.sh: the measured idle map (tools/pancake/util_sample.py of port/v0223-parallel): the stock-preset server started by hand (the harness' own
# command and config), then util_sample.py run three times (short prompt, 32K-context prompt, 64K-context prompt, 400 tokens), engine stopped afterwards.
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/results/utilsample; export O
mkdir -p $O
PY=/home/dan/clone-of-d/src/Strata-win/.venv/bin/python; [ -x "$PY" ] || PY=python3
CFG=$D/results/s520/base.json
cd $D/conswt || exit 1
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib ROCM_PATH=/opt/rocm/core-10.0 HIP_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR=$D/tmp
git -C $D/wt show port/v0223-parallel1:tools/pancake/util_sample.py > $O/util_sample.py || { echo "ERROR no util_sample.py"; exit 1; }
sed -i 's/\r$//' $O/util_sample.py
cat /sys/block/nvme0n1/queue/read_ahead_kb > $O/read_ahead_kb.txt
$PY - <<'PYEOF'
import os, sys
sys.path.insert(0, 'tools/pancake')
import abtest
P = abtest.prompts(['longdec32k', 'longdec64k'])
for name, key in (('short', 'short'), ('p32k', 'longdec32k'), ('p64k', 'longdec64k')):
    open(os.path.join(os.environ['O'], 'prompt-%s.txt' % name), 'w').write(P[key])
print('prompts written')
PYEOF
nohup setsid $PY terminal/serve/server.py --engine strata --config $CFG --port 8080 > $O/server.log 2>&1 &
SRV=$!
t=0; until grep -q "ready: http" $O/server.log 2>/dev/null; do sleep 5; t=$((t+5)); [ $t -ge 900 ] && { echo "ERROR server not ready"; kill -TERM $SRV; exit 1; }; kill -0 $SRV 2>/dev/null || { echo "ERROR server died"; exit 1; }; done
echo "server ready after $t s"
sleep 5
EP=$(pgrep -f "build-hip/strata --serve" | head -1)
echo "engine pid $EP"
for n in short p32k p64k; do
  $PY $O/util_sample.py run --out $O/$n --url http://127.0.0.1:8080 --prompt-file $O/prompt-$n.txt --max-tokens 400 --pid $EP > $O/run-$n.stdout 2>&1
  echo "run $n rc=$?"
  sleep 10
done
kill -TERM $SRV; sleep 8; kill -KILL $SRV 2>/dev/null; pkill -TERM -P $SRV 2>/dev/null
echo UTILSAMPLE_DONE
