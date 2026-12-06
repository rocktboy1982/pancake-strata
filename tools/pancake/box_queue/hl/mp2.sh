#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
cat > hl/mempol_a.txt <<'L'
mempol-p2r-iq2xs|1|sh /home/dan/clone-of-d/pancake-box/leads-test/hl/ft/mem_policy.sh reserve iq2xs --yes
L
cat > hl/mempol_b.txt <<'L'
mempol-p2x-iq2xs|1|sh /home/dan/clone-of-d/pancake-box/leads-test/hl/ft/mem_policy.sh release
L
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1); echo "last=$last"
python3 pf/qinstall.py --tag mpa --lines hl/mempol_a.txt --expect-last "$last" --before nbmemfix-tlg1 --dry-run 2>&1 | tail -n 5 | cut -c1-200
python3 pf/qinstall.py --tag mpa --lines hl/mempol_a.txt --expect-last "$last" --before nbmemfix-tlg1 2>&1 | tail -n 3 | cut -c1-200
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1)
python3 pf/qinstall.py --tag mpb --lines hl/mempol_b.txt --expect-last "$last" --after nbtrntg --dry-run 2>&1 | tail -n 5 | cut -c1-200
python3 pf/qinstall.py --tag mpb --lines hl/mempol_b.txt --expect-last "$last" --after nbtrntg 2>&1 | tail -n 3 | cut -c1-200
grep -n -E '^(nbft-q36-p1b|mempol-p2r-iq2xs|nbmemfix-tlg1|nbtrnqg|nbmemfix-tlg2|nbtrntg|mempol-p2x-iq2xs|nbmake-kn27-102b)\|' stages.txt | cut -c1-60
