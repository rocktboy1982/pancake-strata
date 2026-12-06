#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
grep -q 'screen1()' env-coder4.sh || cat >> env-coder4.sh <<'EOS'
screen1() {
  python3 /home/dan/clone-of-d/pancake-box/leads-test/trimspec.py bench/specs/$2.json bench/specs/$2-1.json $3 +$4 && screen $1 $2-1
}
EOS
sh -n env-coder4.sh && echo env-coder4-ok
sed -i 's/^screen defcheck 703-v0223-defer-finite-check$/screen1 defcheck 703-v0223-defer-finite-check short check/' defcheck.sh
grep -n 'screen' defcheck.sh | head -3
