#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
set -e
python3 $D/hl/hl_health4_patch.py
python3 -c "import ast;ast.parse(open('$D/hl/hl_health4.py').read())" && sh -n $D/hl/hl_health4.sh && echo syntax ok
python3 $D/hl/hl_health4_queue.py
grep -n -E '^(hlauto|q20r2compat|hlhealth4|inkbuild)\|' $D/stages.txt | cut -c1-24
