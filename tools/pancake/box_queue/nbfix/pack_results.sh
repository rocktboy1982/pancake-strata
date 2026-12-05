#!/bin/sh
# read-only except the tar in hl/: collect the 2026-12-05 raw results (small text/json files only) into one tarball
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
find results -maxdepth 3 -type f -newermt '2026-12-05 00:00:00' \( -name '*.stdout' -o -name '*.summary*' -o -name '*.jsonl' -o -name '*.log' -o -name '*.txt' -o -name '*.rc' -o -name '*.header' -o -name '*.json' -o -name '*.failed' -o -name '*.proof*' \) -size -3000k 2>/dev/null | grep -v -E 'engine.log$' > /tmp/res_list.txt
find results -maxdepth 3 -type f -newermt '2026-12-04 21:00:00' ! -newermt '2026-12-05 00:00:00' \( -name 'kvw-s1*' -o -name 'tl-iq3-qg*' -o -name 'tl-iq2-qg*' \) -size -3000k >> /tmp/res_list.txt 2>/dev/null
echo "files: $(wc -l < /tmp/res_list.txt)"
tar czf $D/hl/results-1205.tgz -T /tmp/res_list.txt 2>/dev/null
ls -l $D/hl/results-1205.tgz | cut -c1-80
cp out/nbtest.log out/nbmake-*.log out/nbtrio-*.log out/q4*.log out/nbtpscreen.log out/nbkvw-*.log out/nbtl-*.log out/nbparity102.log out/nbprep102.log hl/ 2>/dev/null; true
