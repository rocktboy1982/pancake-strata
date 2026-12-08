#!/bin/sh
# strip CR from trimspec.py wherever it lives under $D (LF-only rule); backup next to it (.crlf-bak), nothing else touched
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $(find $D/ft $D/nb102 $D/nb $D/pr2 $D/q4 $D/gp $D/pf -name 'trimspec.py' 2>/dev/null); do
  n=$(tr -cd '\r' < $f | wc -c); echo "$f CR=$n"
  if [ "$n" -ne 0 ]; then cp -p $f $f.crlf-bak && tr -d '\r' < $f.crlf-bak > $f.tmp && mv $f.tmp $f && python3 -m py_compile $f && echo "fixed $f"; fi
done
