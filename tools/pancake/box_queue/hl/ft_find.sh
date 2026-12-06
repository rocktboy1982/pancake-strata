#!/bin/sh
# READ-ONLY: locate the harness driver and tool scripts, write the list to $D/hl/ft_find.out
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/ft_find.out
: > "$O"
for n in abtest.py pf_verdict.py trn_run.py ft_run.py env.def; do
  find "$D" -maxdepth 5 -name "$n" -not -path '*/build*' 2>/dev/null | head -8 >> "$O"
done
find "$D" -maxdepth 4 -type d -name specs 2>/dev/null | head >> "$O"
ls "$D" | grep -i -e wbg -e trn -e '^tg' -e 'ft_' -e pf_ | head -40 >> "$O"
ls -d "$D"/*/ 2>/dev/null | grep -v build | head -60 >> "$O"
