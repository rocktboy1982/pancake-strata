#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1); echo "last=$last"
cat hl/mvink_lines.txt | cut -d'|' -f1
python3 pf/qinstall.py --tag mvink2 --lines hl/mvink_lines.txt --expect-last "$last" --after mempol-p2x-iq2xs 2>&1 | tail -n 3 | cut -c1-200
grep -n -E '^(nbft-q36-p1b|mempol-p2x-iq2xs|nbposinkbin|nbpos-ink-unpark|nbposinksmoke|nbposinkscreen|nbmake-kn27-102b|nbft-ink-p1|nbink-park)\|' stages.txt | cut -c1-60
grep -E 'START|END|FAIL' run.log | tail -2 | cut -c1-80
