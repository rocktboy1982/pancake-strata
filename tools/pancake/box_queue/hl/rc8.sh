D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D/results
ls -la pf27orn | head -30
head -c 1500 pf27orn.stdout
echo; grep -a -E 'PROOF|proof|INERT|PROMOTE|drop|VOID' pf27orn.stdout | head -12 | cut -c1-250
echo "== rd-proof"; cat nb/pf27orn.rd-proof.txt; cat nb/pf27orn.rd-header.txt | head -20
