# prep: move partial noise files aside, make q36mv.sh + ftq36b + s1 spec fix
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
A=$D/results/pfnoise-fail-1206; mkdir -p $A
for p in ft-iq2xs ft-iq3s ft-q36q4; do
  for f in results/pf-noise-$p-2026-12-06.jsonl results/pf-noise-$p-2026-12-06.stdout results/pf-noise-$p-2026-12-06; do [ -e "$f" ] && mv "$f" $A/ && echo "moved $f"; done
done
mkdir -p hl/ftq36b
python3 - <<'PY'
import re
src = open("ft/ft_run.sh").read()
a = src.count("|q36-p1|q4-d1|")
src = src.replace("|q36-p1|q4-d1|", "|q36-p1|q36-d1b|q36-p1b|q4-d1|", 1)
old = 'SLN=$SL; case "$SL" in q36o-*) SLN=q36-${SL#q36o-};; esac'
assert old in src
src = src.replace(old, 'SLN=$SL; case "$SL" in q36o-*) SLN=q36-${SL#q36o-};; q36-d1b) SLN=q36-d1;; q36-p1b) SLN=q36-p1;; esac', 1)
old2 = '  cp "$GENDIR/ft-$SLN.json" "$SPECDIR/ft-$SL.json" || { say "ERROR spec copy"; finish 2; }\n'
assert old2 in src
src = src.replace(old2, old2 + '  case "$SL" in q36-d1b|q36-p1b) "$PY" "$D/hl/ftq36b/prooffix.py" "$SPECDIR/ft-$SL.json" >> "$NR/$STAGE.log" 2>&1 || { say "ERROR proof fix"; finish 2; };; esac\n', 1)
open("hl/ftq36b/ft_run.sh", "w", newline="\n").write(src)
print("case-list patched", a)
PY
sh -n hl/ftq36b/ft_run.sh && echo ft_run sh-n ok
diff ft/ft_run.sh hl/ftq36b/ft_run.sh | cut -c1-200
cat > hl/q36mv.sh <<'EOS'
#!/bin/sh
# q36mv.sh: move the dev27wt copy of the q36 box preset aside (it is the 10.0 p24wt copy; the 10.2-patched tfa copy that the stages install differs by one line). Idempotent, never deletes.
D=/home/dan/clone-of-d/pancake-box/leads-test
F=$D/dev27wt/configs/pancake/qwen36-ud-q4_k_xl-q36-box.json
if [ -f "$F" ] && grep -q "core-10.0" "$F"; then
  [ ! -e "$F.p24copy-bak" ] || F2=$F.p24copy-bak.$(date +%H%M%S)
  mv "$F" "${F2:-$F.p24copy-bak}" && echo "q36mv: moved $F aside" || exit 1
else echo "q36mv: nothing to move (absent or already 10.2)"; fi
exit 0
EOS
sh -n hl/q36mv.sh && echo q36mv ok
# s1 spec fix in place (backup)
for f in s1/specs/1600-s1-q36-flags.json s1/specs/1601-s1-q36-resident.json; do [ -e $f.bak-tierfix ] || cp -p $f $f.bak-tierfix; python3 hl/ftq36b/prooffix.py $f; done
