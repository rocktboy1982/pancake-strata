#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
python3 hl/mvink.py || exit 2
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1); echo "last=$last"
python3 pf/qinstall.py --tag mvink --lines hl/mvink_lines.txt --expect-last "$last" --after mempol-p2x-iq2xs --dry-run 2>&1 | tail -n 8 | cut -c1-200
python3 pf/qinstall.py --tag mvink --lines hl/mvink_lines.txt --expect-last "$last" --after mempol-p2x-iq2xs 2>&1 | tail -n 3 | cut -c1-200 || echo "INSERT FAILED: restore with hl/mvink_restore.sh"
grep -n -E '^(mempol-p2x-iq2xs|nbposinkbin|nbpos-ink-unpark|nbposinksmoke|nbposinkscreen|nbmake-kn27-102b|nbft-ink-p1|nbink-park)\|' stages.txt | cut -c1-60
