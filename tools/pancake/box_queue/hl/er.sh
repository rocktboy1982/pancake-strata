#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for n in nbs1-q36fl nbq36pf27-orn; do echo "## $n"; grep -n -i -E 'error|usage|refus|exists|not found|no such|rc=|DONE' out/$n.log | head -8 | cut -c1-230; done
echo "## pfnoise stdout"; tail -n 8 results/pf-noise-ft-iq2xs-2026-12-06.stdout | cut -c1-220
echo "## stack-iq2xs"; tail -n 6 out/nbft-stack-iq2xs.log | cut -c1-200
