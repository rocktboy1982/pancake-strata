D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for d in results out; do
 find $d -maxdepth 4 \( -name '*.engine.log' -o -name '*.log' \) -newermt 2026-12-04 2>/dev/null | grep -i "pf27\|q36\|orn" | head -150
done | while read f; do printf '%s %s\n' "$(stat -c %s "$f")" "$f"; done
echo ---- ; ls -d results/pf27* out/pf27* 2>/dev/null
echo ---- ; tail -5 stages.txt | cut -c1-200
