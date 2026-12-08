#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for f in gdn/gdn_screen.sh kn/kn_run.sh trn/trn_run.sh kv_speed.sh q36kv/kv_speed.sh q36kv/kv_gate.sh; do [ -f $f ] || continue; echo "## $f"; grep -n 'env-p24' $f | cut -c1-210 | head -3; done
echo "## patched copies (rd/...) env lines:"
for f in rd/gp-kvl-q4/*/kv_gate.sh rd/gp-kvl-q4/*/*/kv_gate.sh; do [ -f $f ] && { echo $f; grep -n -E 'env-' $f | cut -c1-200 | head -3; }; done 2>/dev/null
