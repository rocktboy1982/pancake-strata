#!/bin/sh
# READ-ONLY: which hugepage counts the engine asks for, per engine log -> $D/hl/ftcp/hp_needed.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/ftcp/hp_needed.txt
: > "$O"
for f in $(find "$D/results" -maxdepth 3 -name '*.engine.log' -newer "$D/stages.txt.bak-1205" 2>/dev/null | head -300); do
  grep -h -o 'needed [0-9]* 2 MiB pages, vm.nr_hugepages=[0-9]*' "$f" 2>/dev/null | head -1 | sed "s#^#$(basename $f) #" >> "$O"
done
echo "--- distinct" >> "$O"
awk '{print $3}' "$O" | sort | uniq -c | sort -rn | head -20 >> "$O"
echo "--- messages" >> "$O"
for f in $(find "$D/results" -maxdepth 3 -name '*.engine.log' -newer "$D/stages.txt.bak-1205" 2>/dev/null | head -60); do grep -h 'expert arena' "$f" 2>/dev/null | head -1 | cut -c1-260; done | sort | uniq -c | sort -rn | head -12 >> "$O"
