D=/home/dan/clone-of-d/pancake-box/leads-test
date
echo "== D listing"; ls $D | head -150
echo "== stages tail"; wc -l $D/stages.txt; cut -d'|' -f1,2 $D/stages.txt | tail -60
echo "== markers"; ls $D/state | wc -l
echo "== running"; ls -t $D/out | head -3; tail -3 $D/run.log
echo "== df"; df -h /home/dan/clone-of-d /mnt/hdd1 | cat
echo "== models"; ls -la /home/dan/clone-of-d/S*-data/models | head -30
echo "== packs"; ls -la /home/dan/clone-of-d/S*-data/ | head -30
