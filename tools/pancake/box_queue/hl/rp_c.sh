D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results/rd-old/s1q36fl-20261206-085454; ls | head -20; head -30 s1q36fl-summary.txt | cut -c1-260
grep -rl -a 'q36: tier' . | head -3; grep -a -m3 'q36: ' s1q36fl/*base*engine* 2>/dev/null | head -3 | cut -c1-200
ls $D/results/rd-old | grep -i q36 | head
cd $D; grep -n "tier" s1/s1_spec.py | head -5; ls s1/cfg | head -20; cat s1/cfg/s1q36fl.json | head -30
