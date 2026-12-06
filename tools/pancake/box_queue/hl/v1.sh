#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
echo "######## nbs1-pwr3 (s1pwr.stdout)"; sed -n '1,14p' results/s1pwr.stdout | cut -c1-210
echo "######## pf27fa"; f=results/pf27fa.stdout; grep -v 'drafts accepted' $f | sed -n '/^summary/,$p' | cut -c1-200 | head -42
echo "######## pf27tim"; f=results/pf27tim.stdout; grep -v 'drafts accepted' $f | sed -n '/^summary/,$p' | cut -c1-200 | head -34
echo "######## kn27rb"; tail -n 12 out/kn27rb.log | cut -c1-200
