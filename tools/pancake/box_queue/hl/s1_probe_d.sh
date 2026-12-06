#!/bin/sh
# s1_probe_d.sh : READ-ONLY. Real q36 engine log lines (copies are shown, nothing is changed).
D=${S1_D:-/home/dan/clone-of-d/pancake-box/leads-test}
ls $D/results | grep -E 'tfa-q36(kv|q4)' | head -20
for f in $(ls $D/results/tfa-q36kv/*.engine.log 2>/dev/null | head -4); do
  echo "== $f"; grep -a -E 'strata-q36: (context|hybrid experts|prompt experts|[0-9]+ tensors|tier)|dense MMQ|loaded [0-9.]+ GiB' "$f" | cut -c1-330 | head -12
done
echo "== ink-all bin"; B=$D/bin/ink-all.bin; ls -l $B | awk '{print $5}'; for n in STRATA_INK_MAX_PREFILL_CHUNK 'dispatch guard: max_prefill_chunk' 'did not fit' 'RAM tier' 'move to the'; do echo "$n=$(grep -a -c -F -e "$n" $B)"; done
ls $D/results/ink | head -30
