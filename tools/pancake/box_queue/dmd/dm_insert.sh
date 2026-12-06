#!/bin/sh
# dm_insert.sh: queue the dm-disp stages (group 5).  NOT RUN (PC session 2026-12-03).  Idempotent; backup $D/stages.txt.bak-dm-ins; atomic replace (tmp + mv).
#   sh dm_insert.sh --dry-run   print what would change, change nothing
#   sh dm_insert.sh             insert $D/dmd/dm_stage_lines.txt after the stage named by POS (AUDIT3 default: end = the END of stages.txt; the old default hlhealth4 put the 5 stages before every not-yet-run Inkling / Q2_0 stage), or at the END with POS=end
#   sh dm_insert.sh --undo      restore stages.txt from the backup ONLY when stages.txt still equals the file this script wrote (else refuse: someone edited the queue since)
# What it delays: every stage after the anchor that has no state marker yet (listed in the output) waits for the five new stages (about 75-125 min, ESTIMATE).
D=/home/dan/clone-of-d/pancake-box/leads-test
MODE=${1:-run}; POS=${POS:-end}
for f in dmdmake.sh dm_unit.sh dm_h2h.sh dm_prep.sh dm_insert.sh; do sh -n $D/dmd/$f || { echo "BAD syntax $f"; exit 2; }; done
[ -f $D/dmd/dm_stage_lines.txt ] || { echo "no $D/dmd/dm_stage_lines.txt"; exit 2; }
[ -f $D/dmd/1176-dm-pf-dispatch.json ] || { echo "no $D/dmd/1176-dm-pf-dispatch.json"; exit 2; }
git -C $D/wt bundle verify $D/dm-disp.bundle >/dev/null 2>&1 || { echo "the bundle $D/dm-disp.bundle does not verify against $D/wt (prerequisite b9cd0f074 missing?)"; exit 2; }
if [ "$MODE" = --undo ]; then
  [ -f $D/stages.txt.bak-dm-ins ] || { echo "no backup $D/stages.txt.bak-dm-ins"; exit 2; }
  [ -f $D/dmd/stages.after-dm-ins.sha ] || { echo "no record of the written file: refusing"; exit 2; }
  cur=$(sha256sum $D/stages.txt | cut -d' ' -f1); want=$(cat $D/dmd/stages.after-dm-ins.sha)
  [ "$cur" = "$want" ] || { echo "stages.txt changed since dm_insert wrote it: refusing to restore the backup over it (remove the dm stages by hand)"; exit 3; }
  cp $D/stages.txt.bak-dm-ins $D/stages.txt.tmp && mv $D/stages.txt.tmp $D/stages.txt && echo "restored from the backup"; exit 0
fi
grep -q '^dmdmake|' $D/stages.txt && { echo "already queued (dmdmake is in stages.txt)"; exit 0; }
[ "$MODE" = --dry-run ] && DRY=1 || DRY=0
DRY=$DRY POS=$POS D=$D python3 - <<'PY'
import os, sys, hashlib
D = os.environ['D']; POS = os.environ['POS']; DRY = os.environ['DRY'] == '1'
new = [l for l in open(D + '/dmd/dm_stage_lines.txt').read().split('\n') if l.strip() and not l.startswith('#')]
for l in new:
    if len(l.split('|', 2)) != 3: raise SystemExit('bad stage line: ' + l[:60])
src = open(D + '/stages.txt').read().split('\n')
names = [l.split('|')[0] for l in src if l.strip() and not l.startswith('#')]
if POS != 'end' and POS not in names: raise SystemExit('anchor %s missing (POS=end appends)' % POS)
out = []; done = False
for l in src:
    out.append(l)
    if POS != 'end' and l.startswith(POS + '|') and not done: out += new; done = True
if POS == 'end':
    while out and out[-1] == '': out.pop()
    out += new + ['']
    done = True
if not done: raise SystemExit('anchor not inserted')
def marked(n): return any(os.path.exists('%s/state/%s.%s' % (D, n, e)) for e in ('done', 'failed'))
after = names[names.index(POS) + 1:] if POS != 'end' else []
waiting = [n for n in after if not marked(n)]
print('new stages:', [l.split('|')[0] for l in new])
print('position: after %s' % POS if POS != 'end' else 'position: end')
print('these not-yet-run stages now wait behind them (%d): %s' % (len(waiting), ' '.join(waiting[:40])))
if DRY: print('dry run: nothing written'); raise SystemExit(0)
import shutil
shutil.copy(D + '/stages.txt', D + '/stages.txt.bak-dm-ins')
text = '\n'.join(out)
open(D + '/stages.txt.tmp', 'w').write(text)
os.replace(D + '/stages.txt.tmp', D + '/stages.txt')
open(D + '/dmd/stages.after-dm-ins.sha', 'w').write(hashlib.sha256(open(D + '/stages.txt', 'rb').read()).hexdigest() + '\n')
print('queued')
PY
grep -n -E "^(dmdmake|dmdunit|dmdh2h102|dmdscreen|dmdh2h100)[|]" $D/stages.txt | cut -c1-24
