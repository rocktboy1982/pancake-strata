#!/usr/bin/env python3
"""tp_queue.py: append the table-promotion stages at the END of stages.txt.  Usage: python3 tp_queue.py [--dry-run | --undo]
--dry-run: print what would be appended, change nothing.  Default: backup stages.txt.bak-tp, append (atomic replace, LF).  --undo: restore the lines (removes the tp* lines; leaves others)."""
import os, sys
NL = chr(10)
D = os.environ.get('D', '/home/dan/clone-of-d/pancake-box/leads-test')
S = D + '/stages.txt'
P = D + '/tablepromo'
LINES = [
    'tpmake|30|sh %s/tpmake.sh' % P,
    'tpparity|5|sh %s/tpparity.sh' % P,
    'tpscreen|1|sh %s/tpscreen.sh' % P,
]
NAMES = tuple(l.split('|')[0] + '|' for l in LINES)
src = open(S, newline=NL).read().split('\n')
if '--undo' in sys.argv:
    keep = [l for l in src if not l.startswith(NAMES)]
    print('removing', len(src) - len(keep), 'line(s)')
    open(S + '.tmp', 'w', newline=NL).write('\n'.join(keep)); os.replace(S + '.tmp', S); sys.exit(0)
if any(l.startswith(NAMES) for l in src):
    print('already queued'); sys.exit(0)
body = src[:]
while body and body[-1] == '': body.pop()
new = body + LINES
if '--dry-run' in sys.argv:
    print('would append after the last line (%d lines now):' % len(body)); print('\n'.join(LINES)); sys.exit(0)
open(S + '.bak-tp', 'w', newline=NL).write('\n'.join(src))
open(S + '.tmp', 'w', newline=NL).write('\n'.join(new) + '\n'); os.replace(S + '.tmp', S)
print('appended', len(LINES), 'stages; backup', S + '.bak-tp')
