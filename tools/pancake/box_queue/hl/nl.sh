D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
awk -F'|' '{print NR": "$1"|"$2}' stages.txt | sed -n '486,500p'
grep -n '^nbq36mv|' stages.txt | cut -c1-500
ls -la stages.txt* | tail -8
