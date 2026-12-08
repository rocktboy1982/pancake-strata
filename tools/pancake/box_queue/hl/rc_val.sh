D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/rc || exit 1
for f in *.sh; do sh -n $f && echo "sh -n ok $f"; [ "$(grep -c "$(printf '\r')" $f)" = 0 ] || echo "CR in $f"; done
for f in *.py; do python3 -I -c "import sys; compile(open(sys.argv[1],encoding='utf-8').read(), sys.argv[1], 'exec')" $f && echo "py ok $f"; [ "$(grep -c "$(printf '\r')" $f)" = 0 ] || echo "CR in $f"; done
cat $D/nb/rc27.head
sha256sum $D/nb/rc27.bundle
cd $D/wt && git cat-file -e be191c5ba6d3b925039f80d28f65a6a9df7788ea && echo "prereq be191c5ba present in wt"
git bundle verify $D/nb/rc27.bundle 2>&1 | tail -3
git rev-parse -q --verify nbrc27 2>&1 | head -1
ls -d $D/hl/memfix.sh $D/nb102/harn102.py $D/nb102/rd_proof.py $D/nb102/nb_common.sh $D/p24wt/bench/results/2026-12-02-arch/p102_make.sh $D/env-pos27-102.sh $D/dev27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
ls $D/pf27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
ls $D/build-pos27-102/tuning
