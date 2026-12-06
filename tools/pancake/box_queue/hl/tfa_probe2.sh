D=/home/dan/clone-of-d/pancake-box/leads-test
echo "== data dirs"; ls -d /home/dan/clone-of-d/*
for d in /home/dan/clone-of-d/S*; do echo "-- $d"; ls -la $d | head -20; done
echo "== models"; ls -laL /home/dan/clone-of-d/S*/models 2>&1 | head -30
echo "== models rec"; find /home/dan/clone-of-d/S*/models -maxdepth 3 -type f -o -maxdepth 3 -type l 2>/dev/null | head -40
echo "== packs"; ls -la /home/dan/clone-of-d/S*/packs 2>&1 | head -20
echo "== rest of D"; ls $D | sed -n '150,400p' | tr '\n' ' '
