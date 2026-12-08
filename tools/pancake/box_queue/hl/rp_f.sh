D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results/rd-old/s1q36fl-20261206-085454/s1q36fl
for a in dense-mmq-r0-a0 fa-r0-a0; do echo == $a; grep -a -i "mmq\|FA_\|flash\|prefill gemm\|prompt experts" $a.engine.log | cut -c1-250 | head -8; done
cd $D; grep -rn "dense MMQ on" --include=*.cu --include=*.cpp --include=*.h --include=*.hpp dev27wt/src 2>/dev/null | head -3
ls dev27wt | head -30
