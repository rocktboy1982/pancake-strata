#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
python3 -c "
import json
for n in ('1916-pf27-cmp-ornith','1917-pf27-cmp-q36'):
    s=json.load(open('pf27/specs/%s.json'%n)); r=s['cmp']['ref_arm']; print(n, s['base'], s['cmp']['order'], s['cmp'].get('long32k_on_default')); print(json.dumps(s['arms'][r]))
"
head -12 results/q36pf27-orn.rd-binary.txt
for b in build-dev27-102 build-pf27-102; do ls -la $b | head -4; for e in $b/*; do [ -f "$e" ] && [ -x "$e" ] && case $e in *strata) sha256sum $e; sha1sum $e;; esac; done; done
ls results/refcache 2>&1 | head
