#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/pos27wt
grep -rn 'core-10.0' tools bench/*.py bench/*.sh 2>/dev/null | grep -v -E 'abtest.py|quality_gate.py|\.md:' | cut -c1-170 | head -12
echo "## FORCE_CHECK def"; grep -n 'FORCE_CHECK *=' tools/pancake/quality_gate.py | cut -c1-170
echo "## capped.sh"; cat tools/pancake/capped.sh | head -20 | cut -c1-150
echo "## engine log head"; head -n 6 $D/results/gp-q20-qg/gen.json.engine.log | cut -c1-200
