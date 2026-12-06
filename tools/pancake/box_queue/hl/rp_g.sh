D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/dev27wt
grep -rn "dense MMQ on\|STRATA_DENSE_MMQ\|FA_HEAVY_FIRST=1" engine terminal tools 2>/dev/null | head -6 | cut -c1-240
echo ---; grep -a -c "STRATA_DENSE_MMQ" $D/build-dev27-102/strata
grep -a -o "dense MMQ on[^\"]\{0,30\}" $D/build-dev27-102/strata | head -2
grep -a -o "STRATA_Q36_FA_HEAVY_FIRST=1[^\"]\{0,50\}" $D/build-dev27-102/strata | head -2
