#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
for b in $D/build-*; do [ -d "$b" ] || continue; printf '%s: ' "${b##*/}"; for x in strata strata-q36 src/inkling2/strata-inkling strata-q4-lite src/q4lite/strata-q4-lite; do [ -x "$b/$x" ] && printf '%s(%s) ' "$x" "$(date -r $b/$x +%m-%d)"; done; echo; done
for e in dev27-102 up27-102 pos27-102 q4l-102 pf27-102 kn27-102; do echo "== env-$e"; head -4 $D/env-$e.sh | cut -c1-330; grep -E "SPEC_EXE|^cd " $D/env-$e.sh | head -3; done
ls $D/build-q4l-102 | head -5
ls /home/dan/clone-of-d/Strata-data/inkling2-mini 2>&1 | head; ls -l /home/dan/clone-of-d/Strata-data/packs/q2_0 2>&1 | head -5; ls -l /home/dan/clone-of-d/Strata-data/models/Q2_0 | head
ls /home/dan/clone-of-d/Strata-data/models/IQ2_XS /home/dan/clone-of-d/Strata-data/models-new/qwen36-UD-Q6_K_XL /home/dan/clone-of-d/Strata-data/models-new/ornith-Q4_K_M
find / -maxdepth 6 -iname '*qwen4*' 2>/dev/null | head -8
