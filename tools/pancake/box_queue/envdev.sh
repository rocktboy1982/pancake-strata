#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
cp env-pip.sh env-dev.sh
sed -i 's#pipwt#devwt#g' env-dev.sh
grep -q SPEC_EXE env-dev.sh || echo 'export SPEC_EXE=/home/dan/clone-of-d/pancake-box/leads-test/build-dev/strata' >> env-dev.sh
sh -n env-dev.sh && echo env-ok
grep -c 'screen1()' env-dev.sh
sed -i 's/\r$//' devbuild.sh devctest.sh
cp stages.txt tmp/stages.before-replan3.txt
python3 replan3.py
date +%T
