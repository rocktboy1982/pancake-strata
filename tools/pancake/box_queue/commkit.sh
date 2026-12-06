#!/bin/sh
# commkit.sh: the communication kit of port/v0223-product-audit on the idle box (build hop_gpu with hipcc, run the three parts); outputs in results/commkit/
D=/home/dan/clone-of-d/pancake-box/leads-test
K=$D/pawt/tools/pancake/comm_kit
O=$D/results/commkit
export PATH=/opt/rocm/core-10.0/bin:$PATH LD_LIBRARY_PATH=/opt/rocm/core-10.0/lib HIP_VISIBLE_DEVICES=0
PY=/home/dan/clone-of-d/Strata-win/.venv/bin/python; [ -x "$PY" ] || PY=python3
mkdir -p $O
git -C $D/pawt log --oneline -1 > $O/head.txt
hipcc -O2 --offload-arch=gfx1100 -o $O/hop_gpu $K/hop_gpu.cu > $O/hop_gpu.build.txt 2>&1 || { echo "ERROR build"; exit 1; }
$O/hop_gpu mode=all n=20000 nodes=1360 > $O/hop_gpu.tsv 2> $O/hop_gpu.err; echo "hop_gpu rc=$?"
cd $D/pawt/terminal && $PY $K/hop_pipe.py --out $O/hop_pipe.tsv > $O/hop_pipe.stdout 2>&1; echo "hop_pipe rc=$?"
cd $D/pawt/terminal && $PY $K/hop_token.py --out $O/hop_token.tsv > $O/hop_token.stdout 2>&1; echo "hop_token rc=$?"
echo COMMKIT_DONE
