#!/bin/sh
# mrgmake4: fetch dev-decode.bundle into mrgwt, check it out, rebuild build-mrg with the same recipe as mrgmake3 (build4.sh, tests ON). Keeps the previous binary.
D=/home/dan/clone-of-d/pancake-box/leads-test
mkdir -p $D/results/mrgmake4
cd $D/mrgwt || exit 1
git fetch $D/dev-decode.bundle +dev-decode:devhead4 || { echo "ERROR: bundle fetch failed"; exit 1; }
git checkout -f --detach devhead4 || { echo "ERROR: checkout failed"; exit 1; }
git log --oneline -1 > $D/results/mrgmake4/mrgmake4-head.txt
cat $D/results/mrgmake4/mrgmake4-head.txt
ln -sfn $D/build-mrg $D/mrgwt/build-hip
[ -x $D/build-mrg/strata.before-mrgmake4 ] || cp -p $D/build-mrg/strata $D/build-mrg/strata.before-mrgmake4
echo "build start $(date +%T)"
sh $D/build4.sh $D/mrgwt $D/build-mrg ON > $D/results/mrgmake4/mrgmake4.build.out 2>&1
rc=$?
echo "BUILD_RC=$rc build end $(date +%T)"
tail -5 $D/results/mrgmake4/mrgmake4.build.out
grep -E "^FAILED" $D/build-mrg/build.log 2>/dev/null | sed -E "s/^FAILED: //" | cut -c1-140 | sort -u | head -20
ls -l --time-style=+%F_%T $D/build-mrg/strata | cut -c1-120
sha256sum $D/build-mrg/strata
[ $rc -eq 0 ] || { echo "ERROR: build failed rc=$rc"; exit 1; }
[ -x $D/build-mrg/window_split_test ] || [ -n "$(find $D/build-mrg -name window_split_test -type f | head -1)" ] || echo "WARN: window_split_test binary not found"
echo "mrgmake4 OK"
