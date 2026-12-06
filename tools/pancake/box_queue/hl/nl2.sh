D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E '^(nbq36pf27-orn2|nbq36pf27-orn)\|' stages.txt | cut -c1-600
