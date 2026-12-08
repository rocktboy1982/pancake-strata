#!/bin/sh
# q36pf_logits.sh (stage q36pf-cfm-logits): exactness read of the PF_GROUPED / REQUANT_DOWN arms, standalone q36 engine mode (no server): one process per arm,
#   engine --native GGUF --tokens IDS --n 12 --mtp 0 --dump-full-logits FILE   (q36_engine.cu run(): prints 'gen: ids' and the prompt tok/s line; FILE = float32 logits of each of the 12 steps)
# Prompt = 4500 token ids from a fixed generator (NOT real text: UNVERIFIED realism; 3 chunks of the 2048 chunk, so the streamed path (PF_GROUPED) and the 2048-row CPU batch (default) both run).
# Arms: Ornith def / pfg / rq, Qwen3.6 def / pfg.  Compare (q36pf_cmp.py): gen ids equal?, max |dlogit|, argmax agreement per step, mean KL(def||arm).  NOT RUN.  Needs q36pfmake rc 0.
# UNVERIFIED: that the combined binary accepts --tokens / --dump-full-logits on this command line (the q36 parser has them; the family switch is said to pass the line on): rc 6 with a clear line if no 'gen:' line comes out.
. "${TFA_COMMON:-/home/dan/clone-of-d/pancake-box/leads-test/tfa/tfa_common.sh}"
ST=q36pf-cfm-logits
X=$D/build-q36pf/strata
O=$R/$ST; mkdir -p "$O"
ORN=$DATA/models-new/ornith-Q4_K_M/Ornith-1.5-35B-Q4_K_M.gguf
QW=$NVME/models/qwen36-UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
[ "$(cat "$R/q36pfmake.rc" 2>/dev/null)" = 0 ] || fail $ST 2 "q36pfmake.rc is not 0"
need_bin $ST "$X"; need_file $ST "$ORN"; need_file $ST "$QW"
need_free $ST "$NVME" 25
busy_now && fail $ST 3 "an engine or test is running"
python3 - "$O/ids.txt" <<'PY' || fail $ST 2 "cannot write ids"
import sys
s=12345; out=[]
for i in range(4500):
    s=(s*1103515245+12345)&0x7fffffff
    out.append(1000+(s>>8)%29000)
open(sys.argv[1],'w').write(','.join(map(str,out)))
PY
IDS=$(cat "$O/ids.txt")
run() { # run NAME MODEL [ENVVAR=1]
  n=$1; m=$2; e=${3:-}
  say "$ST $n start"
  if [ -n "$e" ]; then env "$e" HIP_VISIBLE_DEVICES=0 timeout -k 30 1500 "$X" --native "$m" --max-context 8192 --mtp 0 --tokens "$IDS" --n 12 --dump-full-logits "$O/$n.bin" > "$O/$n.out" 2> "$O/$n.err"
  else HIP_VISIBLE_DEVICES=0 timeout -k 30 1500 "$X" --native "$m" --max-context 8192 --mtp 0 --tokens "$IDS" --n 12 --dump-full-logits "$O/$n.bin" > "$O/$n.out" 2> "$O/$n.err"; fi
  r=$?; echo "$n rc=$r" >> "$O/arms.txt"
  grep -a -E "gen:|prompt [0-9]+ tokens|hybrid experts|prompt experts|PF_GROUPED|REQUANT_DOWN" "$O/$n.out" "$O/$n.err" | cut -c1-260 >> "$O/arms.txt"
  grep -q "^gen:" "$O/$n.out" || fail $ST 6 "arm $n produced no gen: line (rc=$r; see $O/$n.err; UNVERIFIED command-line pass-through)"
}
: > "$O/arms.txt"
run orn-def "$ORN"
run orn-pfg "$ORN" STRATA_Q36_PF_GROUPED=1
run orn-rq "$ORN" STRATA_Q36_REQUANT_DOWN=1
run qw-def "$QW"
run qw-pfg "$QW" STRATA_Q36_PF_GROUPED=1
python3 "$D/q36pf/q36pf_cmp.py" "$O" orn-def orn-pfg orn-rq qw-def qw-pfg > "$R/$ST-report.txt" 2>&1; rc=$?
cat "$R/$ST-report.txt"
echo "$rc" > "$R/$ST.rc"; echo "$ST DONE rc=$rc"; exit $rc
