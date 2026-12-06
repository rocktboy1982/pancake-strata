#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
for d in */ ; do n=$(ls -A "$d" 2>/dev/null | wc -l); echo "$d $n"; done
echo ---top-files
ls -l | grep -v '^d' | wc -l
