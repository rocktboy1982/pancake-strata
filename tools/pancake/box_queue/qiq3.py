import os,shutil
D='/home/dan/clone-of-d/pancake-box/leads-test'
shutil.copy(D+'/iq3in/1092-v24-iq3s-vs-iq2s-stack.json',D+'/specs-extra/1092-v24-iq3s-vs-iq2s-stack.json')
pack=('iq3pack24|2|. '+D+'/env-p24.sh && SD=/home/dan/clone-of-d/Strata-data && G=$(ls $SD/models/IQ3_S/*00001-of-*.gguf | head -1) && [ -n "$G" ] && [ ! -e $SD/packs/iq3_s/native_experts.txt ] && [ "$(df -BG --output=avail $SD | tail -1 | tr -dc 0-9)" -ge 28 ] && mkdir -p $SD/packs/iq3_s && '
      '{ $ABTEST_PYTHON -c "import numpy" 2>/dev/null && PY=$ABTEST_PYTHON || PY=python3; $PY '+D+'/p24wt/terminal/tools/iq_pack.py --gguf $G --out $SD/packs/iq3_s > '+D+'/results/iq3pack24.log 2>&1; rc=$?; echo "IQ3PACK_DONE rc=$rc" >> '+D+'/results/iq3pack24.log; ls -l $SD/packs/iq3_s >> '+D+'/results/iq3pack24.log 2>&1; [ $rc = 0 ]; }')
scr=('iq3s24|1|. '+D+'/env-p24.sh && [ -s /home/dan/clone-of-d/Strata-data/packs/iq3_s/native_experts.txt ] && cp '+D+'/specs-extra/1092-v24-iq3s-vs-iq2s-stack.json '+D+'/p24wt/bench/specs/ && cp '+D+'/specs-extra/1091*.json '+D+'/p24wt/bench/specs/ 2>/dev/null; . '+D+'/mrgwt/bench/results/2026-12-02-arch/screenp.sh && screenp iq3s24 1092-v24-iq3s-vs-iq2s-stack 1000')
src=open(D+'/stages.txt').read().split('\n'); out=[]
if any(l.startswith('iq3pack24|') for l in src): print('already'); raise SystemExit
for l in src:
    n=l.split('|')[0]
    if n in ('iq3chk','iq3pack','iq3s') and not l.startswith('#'):
        l='# PARKED 2026-12-02 (replaced by iq3pack24/iq3s24 on the v0.2.24 port) '+l
    out.append(l)
    if n=='p24sctl': out+=[pack,scr]
open(D+'/stages.txt.bak-iq3','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('p24sctl'); print('queue:',act[i-2:i+8])
