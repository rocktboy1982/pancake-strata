#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
sed -i 's/\r$//' devbuild.sh devctest.sh
sh -n devbuild.sh && sh -n devctest.sh && echo scripts-ok
if ! grep -q "dev not built" env-dev.sh; then
  { echo '[ -x /home/dan/clone-of-d/pancake-box/leads-test/build-dev/strata ] || { echo "ERROR: dev not built (build-dev/strata missing)"; exit 1; }'; cat env-dev.sh; } > env-dev.sh.new && mv env-dev.sh.new env-dev.sh
fi
sh -n env-dev.sh && echo env-ok; head -2 env-dev.sh | cut -c1-140
rm -f state/devbuild.done state/devctest.done
ls state | grep -E 'devbuild|devctest|sc1' || echo "markers removed"
