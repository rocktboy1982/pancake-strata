D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "== stage lines"; grep -E '^(gp-kvl-orn|gp-kvg-orn-l|gp-kvg-orn|nbkvw-c-orn)\|' stages.txt | cut -c1-700
echo "== q36kv dir"; ls -la q36kv | head -40
echo "== gp scripts"; ls gp 2>/dev/null | head -30
echo "== run.log kvl/kvg"; grep -E 'gp-kv' run.log | tail -12
echo "== results gp-kvl*"; ls results | grep -i -E 'kvl|kvg' | head -20; ls results/nb | grep -E 'gp-kv' | head -20
