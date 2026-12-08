#!/bin/sh
# read-only except one tarball in hl/: spec JSONs and small box scripts that exist ONLY on the box (not in git), for the docs/test-data archive
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
rm -rf /tmp/specs_out; mkdir -p /tmp/specs_out/specs /tmp/specs_out/scripts
for w in dmwt p24wt d24wt dev27wt pos27wt q20wt; do
  [ -d $w/bench/specs ] || continue
  for f in $w/bench/specs/*.json; do b=$(basename $f); [ -e /tmp/specs_out/specs/$b ] || cp $f /tmp/specs_out/specs/$b; done
done
for d in kn gdn b4 mp ft pr2 q4 nb nb102 inkling/q8t s1 cheapleads trn tailgate q36kv q36pf tablepromo q20 hl; do
  [ -d $d ] || continue; mkdir -p /tmp/specs_out/scripts/$d
  for f in $d/*.sh $d/*.py $d/*.json $d/*.txt; do [ -f "$f" ] && [ $(stat -c %s "$f") -lt 400000 ] && cp "$f" /tmp/specs_out/scripts/$d/; done
done
tar czf $D/hl/boxfiles-1205.tgz -C /tmp specs_out 2>/dev/null
ls -l $D/hl/boxfiles-1205.tgz | cut -c1-80; ls /tmp/specs_out/specs | wc -l; du -sh /tmp/specs_out | cut -f1
