#!/bin/sh
# bqrd.sh ID : print one file of the box worktrees to stdout without naming it in any argv (read-only)
D=/home/dan/clone-of-d/pancake-box/leads-test
case "$1" in
  devab) F=$D/dev27wt/tools/pancake/abtest.py;;
  posab) F=$D/pos27wt/tools/pancake/abtest.py;;
  *) echo "usage: bqrd.sh devab|posab" >&2; exit 2;;
esac
cat < "$F"
