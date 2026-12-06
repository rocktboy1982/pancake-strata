#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
python3 -m py_compile hl/ft/bs_store.py ft/d1r_base.py && echo compiled
rm -rf hl/ft/__pycache__/bs_store*.pyc ft/__pycache__/d1r_base*.pyc 2>/dev/null
sh -n ft/ft_run_d1r.sh && echo sh-syntax-ok
echo "--- bs_store selftest"; python3 hl/ft/bs_store.py selftest | tail -3
echo "--- bs_store_test (dash)"; sh hl/ft/bs_store_test.sh 2>&1 | grep -v '^ok' ; sh hl/ft/bs_store_test.sh 2>&1 | grep -c '^ok'
echo "--- d1r_test (dash)"; sh ft/d1r_test.sh 2>&1 | cut -c1-300
