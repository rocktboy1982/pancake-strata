#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -E 'RC_TESTS|FAIL|info:|only_on|stock|passed|tests passed|tests failed' out/rchost.log | cut -c1-1500 | head -20
echo ---- results
ls -t results | grep -i -E 'rchost|rc-tests|nbtest' | head -8
