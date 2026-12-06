D=/home/dan/clone-of-d/pancake-box/leads-test
cat $D/env-pos27-102.sh
echo ---- failed; cat $D/results/nb/nbtest-up27.failed; cat $D/results/nb/nbtest-pos27.failed
echo ---- logs; grep -h "duration\|NB_USABLE" $D/results/nb/nbmake-pos27-102.log | cut -c1-300
ls $D/build-pos27-102 | head -30; ls $D/build-pos27-102 | wc -l; ls $D/build-pos27-102/CTestTestfile.cmake
echo ---- q20
grep -n "gp-q20ret\|gp-q20park\|gp-q20" $D/stages.txt | cut -c1-200
ls -la $D/../Strata-data/models/Q2_0 2>&1 | head -5
echo --- iq
ls -la $D/../Strata-data/models/IQ3_S $D/../Strata-data/models/IQ2_XS 2>&1 | head -12
echo --- models
ls -la $D/../models | head; ls $D/../models/qwen36-UD-Q4_K_XL $D/../Strata-data/models-new/ornith-Q4_K_M 2>&1 | head
ls $D/../Strata-data/packs | head -20
ls $D/pf27wt/configs/pancake | grep -i "q36-box"; ls $D/dev27wt/configs/pancake | grep -i "q36-box"
ls $D/dev27wt/bench/specs | grep 1500; ls $D/pos27wt/bench/specs | grep 1500
