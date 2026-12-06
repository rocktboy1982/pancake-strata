D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo LOCK-BUSY; exit 3; }; sleep 30; done
echo "lock held"
LAST=$(grep -v '^#' stages.txt | grep -v '^$' | tail -1 | cut -d'|' -f1); echo "last=$LAST"
python3 pf/qinstall.py --tag rp1206 --lines hl/rp_cands.txt --expect-last "$LAST" --before nbmemfix-tlg1 --dry-run 2>&1 | tail -25 | cut -c1-220
if [ "${GO:-0}" = 1 ]; then
 python3 pf/qinstall.py --tag rp1206 --lines hl/rp_cands.txt --expect-last "$LAST" --before nbmemfix-tlg1 2>&1 | tail -15 | cut -c1-220
fi
rmdir hl/stages.lock && echo "lock released"
