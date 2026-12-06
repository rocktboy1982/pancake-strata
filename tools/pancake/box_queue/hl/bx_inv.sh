#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
nice -n 19 find . -maxdepth 5 \
  \( -type d \( -name 'build*' -o -name '*wt' -o -name '*wt-backup*' -o -name rd -o -name results -o -name out -o -name 'state*' -o -name stock.git -o -name tmp-gguf-venv -o -name __pycache__ -o -name node_modules -o -name .git -o -name 'blcp*' -o -name ftcp -o -name tmp -o -name tv2 \) -prune \) -o \
  \( -type f -size -1024k \( -name '*.sh' -o -name '*.py' -o -name '*.json' -o -name '*.txt' -o -name '*.def' -o -name '*.cfg' \) \
     ! -name '*.bak*' ! -name '*.saved' ! -name 'rd-*.txt' ! -name '*.out' ! -name '*.log' -print \) > /tmp/bx_cand.lst
wc -l < /tmp/bx_cand.lst
: > /tmp/bx_inv.txt
while read f; do
  s=$(sha1sum "$f" | cut -c1-40)
  m=$(stat -c '%s %Y' "$f")
  echo "$s $m $f" >> /tmp/bx_inv.txt
done < /tmp/bx_cand.lst
wc -l < /tmp/bx_inv.txt
