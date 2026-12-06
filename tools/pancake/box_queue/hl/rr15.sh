#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
tail -n 60 out/kn27rb2.log | cut -c1-230 | head -48
