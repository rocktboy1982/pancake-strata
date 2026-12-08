D=/home/dan/clone-of-d/pancake-box/leads-test
grep -h 'CAP=\|capped' $D/stages.txt $D/stages.txt.bak-iq3t $D/stages.txt.bak-iq3m 2>/dev/null | cut -c1-600 | head -4
grep -n 'capped\|CAP' $D/p24wt/tools/pancake/abtest.py | head -8 | cut -c1-200
cat $D/env-pos.sh | head -3
echo ---; tail -5 $D/run.log; ls $D/state | grep -c done
ls $D/q20 $D/q20build | head -40
echo; cat $D/state-q20/* 2>/dev/null | head -5; ls $D/state-q20
ls $D/p24wt/tools/pancake | grep -c .
ls $D/p24wt/tools/pancake/capped.sh
cat $D/trimspec.py | head -20
du -sh /mnt/hdd1/archive-pancake/* 2>/dev/null
