#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
for e in env*.sh; do
  n=$(grep -c -- '--regime-retries 5' $e)
  [ "$n" -gt 0 ] && sed -i 's/--regime-retries 5/--regime-retries 2/g' $e && echo "$e: $n -> 2"
  sh -n $e || echo "SYNTAX $e"
done
grep -h -o -- '--regime-retries [0-9]' env*.sh | sort | uniq -c
