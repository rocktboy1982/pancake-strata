D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -1 stages.txt | cut -d'|' -f1
python3 pf/qinstall.py --tag pfg27a --lines hl/pfg27.txt --expect-last q4xple --after nbkvw-c-orn 2>&1 | tail -14 | cut -c1-260
echo "rc=$?"
echo "== queue now"; awk -F'|' '{print NR": "$1"|"$2}' stages.txt | sed -n '488,500p'; wc -l stages.txt; ls -la stages.txt.bak-pfg27a
echo "== lines identical to hl/pfg27.txt?"; grep -E '^pf27(cfo|klo|cf64|cfq|klq|tgo|tgq)\|' stages.txt | cmp - hl/pfg27.txt && echo identical
tail -2 run.log
