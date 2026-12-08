#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "## py102 in stdout/log"; grep -c py102 results/gp-q20-qg.stdout out/gp-q20-qg.log 2>/dev/null
echo "## hardcodes in pos27wt tools/pancake"; grep -rn 'core-10.0' pos27wt/tools/pancake/*.py | cut -c1-170 | head -12
echo "## quality_gate engine spawn"; sed -n 125,160p pos27wt/tools/pancake/quality_gate.py | cut -c1-170
echo "## ps env"; ls results/gp-q20-qg/*.log 2>/dev/null | head -3
