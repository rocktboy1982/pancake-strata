D=/home/dan/clone-of-d/pancake-box/leads-test
ls -la /home/dan/clone-of-d/models/qwen36-UD-Q4_K_XL/ /home/dan/clone-of-d/S*/packs/qwen36-ud-q4_k_xl/tokenizer | head -20
for b in build-p24 build-pos build-mrg build-d24 build-q20 build-stock; do echo "-- $b"; ls -la $D/$b/strata $D/$b/strata-q36 $D/$b/src/*/strata-* 2>/dev/null | cut -c1-140 | head -6; done
find $D/build-p24 -maxdepth 4 -name 'strata*' -type f -perm -u+x 2>/dev/null | head
ls $D/p24wt/configs/pancake | grep -i 'qwen36\|ornith'
ls $D/p24wt/bench/specs | grep -i q36 | head
cat $D/p24wt/configs/pancake/qwen36-ud-q4_k_xl-q36.json 2>/dev/null | head -60
ls $D/results | grep -i 'q36\|qwen36' | head
free -g | head -2; ls /sys/class/net | head; 
