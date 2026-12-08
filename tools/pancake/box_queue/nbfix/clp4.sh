#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -n -i -E 'exist|refus|never|error|usage' out/nbcl-pass.log | head -6 | cut -c1-220
ls -l --time-style=+%T results | grep -i 'cl-pass-scr' | head -6 | cut -c1-100
