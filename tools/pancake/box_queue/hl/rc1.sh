D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== date"; date
echo "== ls pf hl"; ls pf hl | head -80
echo "== stages total"; wc -l stages.txt
echo "== last 3 stages"; tail -3 stages.txt | cut -c1-600
echo "== near pwr3/pf27"; grep -n -E '^(nbs1-pwr3|pf27orn|pf27fa|pf27tim|nbmake-pf27)' stages.txt | cut -c1-900
echo "== run.log tail"; tail -8 run.log | cut -c1-300
echo "== df"; df -h /mnt/pancake | tail -1
echo "== qinstall usage"; python3 pf/qinstall.py --help 2>&1 | head -30
