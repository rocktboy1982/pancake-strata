import os,subprocess
D='/home/dan/clone-of-d/pancake-box/leads-test'
# extract into p24wt, strip CR from scripts/specs/patches
os.system('tar xmf '+D+'/rocm102p24sync.tar -C '+D+'/p24wt')
for rel in ('bench/results/2026-12-02-arch','bench/specs','tools/pancake/box_chains'):
    os.system("grep -lI $'\r' "+D+"/p24wt/"+rel+"/* 2>/dev/null | head -0")
os.system("cd "+D+"/p24wt && sed -i 's/\r$//' bench/results/2026-12-02-arch/p102_*.sh bench/results/2026-12-02-arch/env-p24-102.sh bench/results/2026-12-02-arch/screenp.sh bench/results/2026-12-02-arch/gpu_clock_log.sh bench/results/2026-12-02-arch/*.patch bench/results/2026-12-02-arch/tune615-bf16.sh bench/specs/1110-*.json bench/specs/1111-*.json tools/pancake/box_chains/tune-hipblaslt.v1.sh")
os.system('cp '+D+'/p24wt/bench/results/2026-12-02-arch/env-p24-102.sh '+D+'/env-p24-102.sh')
new={l.split('|')[0]:l.rstrip('\n') for l in open(D+'/p102_stage_lines.txt') if l.strip()}
order=['p102make','p102res','p102tests','p102install','tune102p','tune102p-rep','a102p','a1111']
src=open(D+'/stages.txt').read().split('\n')
if any(l.startswith('p102make|') for l in src): print('already'); raise SystemExit
out=[]
for l in src:
    out.append(l)
    if l.startswith('up24|'): out+=[new[k] for k in order]
open(D+'/stages.txt.bak-p102','w').write('\n'.join(src))
open(D+'/stages.txt.tmp','w').write('\n'.join(out)); os.replace(D+'/stages.txt.tmp',D+'/stages.txt')
act=[l.split('|')[0] for l in out if l.strip() and not l.startswith('#')]
i=act.index('up24'); print('queue:',act[i-3:i+12])
print('env file lines',len(open(D+'/env-p24-102.sh').read().split('\n')), 'CR in stage file:', '\r' in open(D+'/stages.txt',newline='').read())
