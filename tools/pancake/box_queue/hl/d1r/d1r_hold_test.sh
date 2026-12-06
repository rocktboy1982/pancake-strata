#!/bin/sh
# d1r_hold_test.sh: stub test of d1r_hold.py (PF_D = temp dir).  rc 0 = ok.
HERE=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d /tmp/d1rh.XXXXXX); trap 'rm -rf "$T"' EXIT
mkdir -p $T/state; : > $T/run.log
printf 'a|1|x\nnbft-q4-p2|5|P\nnbft-q4-d1|5|PREREAD=1 sh .../ft_run.sh q4-d1\nnbft-q4-p1|5|Q\nq4dspec|10|S\nnbft-q4-d1r|5|R\nq4dminp|10|M\n' > $T/stages.txt
printf '# old\nz|1|z\n' > $T/stages.held.txt
cp $T/stages.txt $T/orig.txt
F=0; ck() { if [ "$1" = "$2" ]; then echo "ok   $3"; else echo "FAIL $3 ($1 vs $2)"; F=1; fi; }
export PF_D=$T
python3 $HERE/d1r_hold.py --dry-run | tail -1; ck "$(cmp -s $T/stages.txt $T/orig.txt && echo same)" same "dry run changes nothing"
python3 $HERE/d1r_hold.py | tail -1
ck "$(grep -c '^nbft-q4-d1|' $T/stages.txt)" 0 "old line removed"; ck "$(wc -l < $T/stages.txt)" 6 "exactly one line removed"
ck "$(grep -c 'reduced copy nbft-q4-d1r replaces it' $T/stages.held.txt)" 1 "held comment written"; ck "$(grep -c '^nbft-q4-d1|' $T/stages.held.txt)" 1 "held line kept"
python3 $HERE/d1r_hold.py > /dev/null 2>&1; ck "$?" 1 "second hold refused (backup / not found)"
python3 $HERE/d1r_hold.py --undo | tail -1
ck "$(grep -n '^nbft-q4-d1|' $T/stages.txt | cut -d: -f1)" 3 "undo: old line back after nbft-q4-p2"; ck "$(grep -c '^nbft-q4-d1r|' $T/stages.txt)" 0 "undo: d1r line moved out"
ck "$(grep -c '^nbft-q4-d1r|' $T/stages.held.txt)" 1 "undo: d1r kept in held"
sed -i 's/^/&/' $T/stages.txt
# refusals: running / marked
rm -f $T/stages.txt.bak-d1rhold $T/stages.txt.bak-d1rundo; cp $T/orig.txt $T/stages.txt; touch $T/state/nbft-q4-d1.done
python3 $HERE/d1r_hold.py > /dev/null 2>&1; ck "$?" 1 "marked old line: refused"; rm $T/state/nbft-q4-d1.done
echo "x START nbft-q4-d1" > $T/run.log; echo "2026-12-06 00:00:00 START nbft-q4-d1" > $T/run.log
python3 $HERE/d1r_hold.py > /dev/null 2>&1; ck "$?" 1 "running old line: refused"
[ $F = 0 ] && echo D1R_HOLD_TEST ok || echo D1R_HOLD_TEST FAILED; exit $F
