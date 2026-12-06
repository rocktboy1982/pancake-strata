D=/home/dan/clone-of-d/pancake-box/leads-test
wc -l $D/stages.txt; awk -F'|' 'NR>=516 && NR<=532 {print NR": "$1"|"$2}' $D/stages.txt
ls -d $D/hl/stages.lock 2>&1 | head -1
diff <(cat $D/stages.txt.bak-rc1) <(cat $D/stages.txt) | grep -c '^<'
