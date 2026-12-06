# queue_q20.py - runs ON THE BOX (python3) by the coordinator, NOT RUN.  Appends the Q2_0 stages (q20ret, q20base, q20flags) at the END of stages.txt.
#   python3 queue_q20.py                    append q20ret, q20base, q20flags at the end (q20ret REFUSES by itself, rc 3, when the disk floor would be broken)
#   python3 queue_q20.py --gates            also append qgq20, tgq20, tgq20h (only when the owner wants the gates in the same run)
#   python3 queue_q20.py --park-ink         also insert stage inkpark (stage_lines_park.txt) before q20ret: parks the SQ-10 / Vision / DFlash2 Inkling files on the HDD (owner decision)
#   python3 queue_q20.py --ink-gguf-to-hdd  prefix INK_OUT=/mnt/hdd1/archive-pancake/inkling2-mini to the still-pending stages inkdlgguf and inkvkbench (the 11.43 GB GGUF is then downloaded to the HDD, not the nvme);
#                                           this EDITS two lines another agent queued: needs the coordinator's / owner's OK.  Skipped for a stage that is done or already carries INK_OUT.
# Idempotent (a second run prints 'already'), writes the backup stages.txt.bak-q20 (never overwrites an existing one: adds a time suffix), atomic replace.
import os, sys, time
D = '/home/dan/clone-of-d/pancake-box/leads-test'
Q = D + '/q20'
args = sys.argv[1:]
gates = '--gates' in args
park = '--park-ink' in args
redir = '--ink-gguf-to-hdd' in args
need = ['q20ret.sh', '1300-q20-baseline.json', '1301-q20-flags.json', 'q20-gate-spec.json', 'gate_summary_q20.py', 'qg_q20.sh', 'tg_q20.sh', 'stage_lines.txt', 'stage_lines_gates.txt', 'stage_lines_park.txt', 'hddpark.sh']
for f in need:
    if not os.path.isfile(Q + '/' + f):
        raise SystemExit('missing ' + Q + '/' + f)
def lines(name):
    return [l.replace('$D', D) for l in open(Q + '/' + name).read().split('\n') if l.strip() and not l.startswith('#')]
main = lines('stage_lines.txt')
extra = lines('stage_lines_gates.txt') if gates else []
src = open(D + '/stages.txt').read().split('\n')
if any(l.startswith('q20ret|') for l in src):
    print('already'); raise SystemExit
cur = [l for l in src if l.strip() != '']
ret = [l for l in main if l.startswith('q20ret|')]
rest = [l for l in main if not l.startswith('q20ret|')] + extra
if park:
    ret = lines('stage_lines_park.txt') + ret
out = cur + ret + rest
if redir:
    HDDOUT = '/mnt/hdd1/archive-pancake/inkling2-mini'
    for i, l in enumerate(out):
        nm = l.split('|')[0]
        if nm in ('inkdlgguf', 'inkvkbench') and not os.path.exists(D + '/state/' + nm + '.done') and 'INK_OUT=' not in l:
            p = l.split('|', 2)
            out[i] = p[0] + '|' + p[1] + '|INK_OUT=' + HDDOUT + ' ' + p[2]
            print('redirected', nm)
bak = D + '/stages.txt.bak-q20'
if os.path.exists(bak):
    bak += '.' + time.strftime('%H%M%S')
open(bak, 'w').write('\n'.join(src))
open(D + '/stages.txt.tmp', 'w').write('\n'.join(out) + '\n')
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
print([l.split('|')[0] for l in out if l.strip() and not l.startswith('#')][-8:])
