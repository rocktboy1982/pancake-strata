#!/bin/sh
# read-only: stage scripts that pass --outlier / --block together with --tier screen (rejected by the harness)
D=/home/dan/clone-of-d/pancake-box/leads-test
for f in $D/nb102/*.sh $D/nb/*.sh $D/s1/*.sh $D/cheapleads/*.sh $D/trn/*.sh $D/gdn/*.sh $D/b4/*.sh $D/mp/*.sh $D/kn/*.sh $D/inkling/q8t/*.sh $D/inkling/fast/*.sh $D/pr2/*.sh $D/tailgate/*.sh $D/q36kv/*.sh $D/q36pf/*.sh $D/q4/*.sh $D/tablepromo/*.sh; do
  [ -f "$f" ] || continue
  grep -H -n -E -- '--outlier|--block' "$f" | grep -E -- 'tier screen|--tier' | cut -c1-260
done
echo ---screen-lines-with-outlier-anywhere
for f in $D/nb102/*.sh $D/nb/*.sh $D/s1/*.sh $D/cheapleads/*.sh $D/trn/*.sh $D/gdn/*.sh $D/b4/*.sh $D/mp/*.sh $D/kn/*.sh $D/pr2/*.sh $D/q4/*.sh; do
  [ -f "$f" ] || continue
  grep -H -n -E -- 'tier (screen|confirm)|TIER=' "$f" | cut -c1-200
done | head -40
