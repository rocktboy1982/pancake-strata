#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 6 out/pf27orn.log | cut -c1-200
ls -t results | grep -i pf27 | head -6
f=$(ls -t results/pf27*orn*.stdout results/pf27/*orn*.stdout 2>/dev/null | head -1); echo "## $f"
grep -v 'drafts accepted' $f | sed -n '/^summary/,$p' | cut -c1-210 | head -50
echo "## resident / timing lines"
grep -h -E 'hybrid experts|prompt experts|PREFILL_TIMING|prefill timing|pt_|REQUANT' results/pf27*/*.engine.log results/pf27*.engine.log 2>/dev/null | head -14 | cut -c1-200
