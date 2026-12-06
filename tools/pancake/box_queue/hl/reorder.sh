#!/bin/sh
# 1) place the kn27 L11 fix files (backups .bak-1206); 2) under the edit lock: remove the 7 pf27 confirm/KL/gate lines (no markers), insert the kn27rb2 pair after nbtrntg, re-insert the 7 pf27 lines after kn27rb2 (owner click: repairs + tail gates first).
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D
git -C dev27wt bundle verify $D/nb/kn27.bundle > hl/kn27b.verify 2>&1 && echo "bundle verify ok" || { echo "bundle verify FAILED"; cat hl/kn27b.verify | tail -n 3; exit 2; }
sh -n bq27/kn27_rawbuf_102b.sh && echo "sh -n ok"
n=0; until mkdir hl/stages.lock 2>/dev/null; do n=$((n+1)); [ $n -gt 20 ] && { echo "lock busy"; exit 3; }; sleep 15; done
trap 'rmdir hl/stages.lock' EXIT
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1); echo "last=$last"
grep -E 'START|END|FAIL' run.log | tail -1 | cut -c1-90
sh hl/pfg27_undo.sh | tail -n 12
sh hl/pfg27_undo.sh --apply | tail -n 5 || { echo "undo failed"; exit 4; }
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1)
python3 pf/qinstall.py --tag kn27b --lines hl/kn27b_lines.txt --expect-last "$last" --after nbtrntg --dry-run 2>&1 | tail -n 6 | cut -c1-200
python3 pf/qinstall.py --tag kn27b --lines hl/kn27b_lines.txt --expect-last "$last" --after nbtrntg 2>&1 | tail -n 4 | cut -c1-200 || { echo "kn27 insert failed"; exit 5; }
last=$(grep -v '^#' stages.txt | tail -n 1 | cut -d'|' -f1)
python3 pf/qinstall.py --tag pfg27b --lines hl/pfg27.txt --expect-last "$last" --after kn27rb2 --dry-run 2>&1 | tail -n 6 | cut -c1-200
python3 pf/qinstall.py --tag pfg27b --lines hl/pfg27.txt --expect-last "$last" --after kn27rb2 2>&1 | tail -n 4 | cut -c1-200 || { echo "pfg27 insert failed"; exit 6; }
grep -n -E '^(nbkvw-c-orn|nbq36mv|nbtrnqg|nbtrntg|nbmake-kn27-102b|kn27rb2|pf27cfo|pf27tgq|pfnoise-ft-q4)\|' stages.txt | cut -c1-50
