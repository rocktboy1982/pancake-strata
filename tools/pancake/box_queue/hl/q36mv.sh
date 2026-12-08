#!/bin/sh
# q36mv.sh: move the dev27wt copy of the q36 box preset aside (it is the 10.0 p24wt copy; the 10.2-patched tfa copy that the stages install differs by one line). Idempotent, never deletes.
D=/home/dan/clone-of-d/pancake-box/leads-test
F=$D/dev27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
if [ -f "$F" ] && grep -q "core-10.0" "$F"; then
  [ ! -e "$F.p24copy-bak" ] || F2=$F.p24copy-bak.$(date +%H%M%S)
  mv "$F" "${F2:-$F.p24copy-bak}" && echo "q36mv: moved $F aside" || exit 1
else echo "q36mv: nothing to move (absent or already 10.2)"; fi
exit 0
