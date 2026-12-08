#!/bin/sh
# ftval1 was REFUSED by rd_patch: the script lived in $D/hl (1965 files): copy the 2 files to their own dir $D/ftval, fix the HL path, requeue as ftval2 (+ memfix) after mempol-p2x-iq2xs
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
mkdir -p ftval && cp -p hl/ftval/ftval_run.sh hl/ftval/dv_compare.py ftval/ || exit 2
sed -i -e 's#^HL=\$D/hl/ftval;#HL=$D/ftval;#' -e 's#\$D/hl/ftval/ftval_run.sh#$D/ftval/ftval_run.sh#' ftval/ftval_run.sh
grep -n -E '^HL=' ftval/ftval_run.sh | cut -c1-120
sh -n ftval/ftval_run.sh && echo shok
sh ftval/ftval_run.sh --check 2>&1 | tail -n 12 | cut -c1-200
cat > hl/ftv2_lines.txt <<'L'
nbmemfix-ftv2|1|sh /home/dan/clone-of-d/pancake-box/leads-test/hl/memfix.sh
ftval2|5|RD_STAGE=ftval2 RD_LABEL=ftval1 sh /home/dan/clone-of-d/pancake-box/leads-test/nb102/rd_run.sh build-dev27-102 sh /home/dan/clone-of-d/pancake-box/leads-test/ftval/ftval_run.sh
L
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1); echo "last=$last"
python3 pf/qinstall.py --tag ftv2 --lines hl/ftv2_lines.txt --expect-last "$last" --after mempol-p2x-iq2xs --dry-run 2>&1 | tail -n 6 | cut -c1-200
python3 pf/qinstall.py --tag ftv2 --lines hl/ftv2_lines.txt --expect-last "$last" --after mempol-p2x-iq2xs 2>&1 | tail -n 3 | cut -c1-200
grep -n -E '^(nbtrntg|mempol-p2x-iq2xs|nbmemfix-ftv2|ftval2|nbposinkbin)\|' stages.txt | cut -c1-60
