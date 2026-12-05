#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -E 'env-|ENVFILE|\. "|core-10|source ' wbg/*.sh | cut -c1-200 | head -20
echo ---; grep -E '^gp-q20' stages.txt | cut -c1-200
