#!/bin/sh
# unpark_test.sh: sandbox test of ink_unpark.sh on the box (small files, paths rewritten into $UT; nothing outside $UT is touched except reading).
D=/home/dan/clone-of-d/pancake-box/leads-test
UT=$D/tmp/ut_unpark
S=$D/hl/ink_unpark.sh
O=$D/hl/unpark_test.out
exec > $O 2>&1
case "$UT" in /home/dan/clone-of-d/pancake-box/leads-test/tmp/ut_unpark) ;; *) echo bad UT; exit 9;; esac
[ -d /home/dan/clone-of-d/pancake-box/leads-test/tmp/ut_unpark ] && rm -rf /home/dan/clone-of-d/pancake-box/leads-test/tmp/ut_unpark
mkdir -p $UT/leads/results $UT/data $UT/hdd
sed -e "s#/home/dan/clone-of-d/pancake-box/leads-test#$UT/leads#g" -e "s#/home/dan/clone-of-d/Strata-data/inkling2-mini#$UT/data#g" -e "s#/mnt/hdd1/archive-pancake/inkling2-mini#$UT/hdd#g" $S > $UT/ink_unpark_rw.sh
F1=Inkling-2-Mini-SQ-10.strata; F2=Inkling-2-Mini-Vision-v2.strata; F3=dflash2.safetensors
park() { # create the parked state for the files named in $@ (fresh random content), log the hash like hddpark.sh
  for f in "$@"; do
    [ -L $UT/data/$f ] && rm -f $UT/data/$f
    [ -f $UT/data/$f ] && rm -f $UT/data/$f
    [ -f $UT/hdd/$f ] || head -c 6000000 /dev/urandom > $UT/hdd/$f
    ln -s $UT/hdd/$f $UT/data/$f
    h=$(sha256sum $UT/hdd/$f | cut -c1-16)
    echo "2026-12-03 22:13:37 PARKED $UT/data/$f -> $UT/hdd/$f ($h)" >> $UT/leads/results/hddpark.log
    echo 6000000 > $UT/data/$f.ok
  done
}
state() { for f in $F1 $F2 $F3; do if [ -L $UT/data/$f ]; then echo "  $f: symlink"; elif [ -f $UT/data/$f ]; then echo "  $f: real $(stat -c %s $UT/data/$f) B sha $(sha256sum $UT/data/$f | cut -c1-12) (hdd $(sha256sum $UT/hdd/$f | cut -c1-12))"; else echo "  $f: MISSING"; fi; done; ls $UT/data | grep part; }
run() { echo "--- run: $*"; env "$@" sh $UT/ink_unpark_rw.sh | grep -v "^$" | cut -c1-230; echo "[rc of script via file: $(cat $UT/leads/results/ink/inkunpark.rc)]"; }
echo "=== 1 normal"; park $F1 $F2 $F3; run INKUNPARK_FLOOR_GIB=1; state
echo "=== 2 idempotent rerun"; run INKUNPARK_FLOOR_GIB=1; state
echo "=== 3 floor refusal (floor 100000 GiB)"; park $F1 $F2 $F3 2>/dev/null; rm -f $UT/hdd/$F1.x; run INKUNPARK_FLOOR_GIB=100000; state
echo "=== 4 park-log hash differs for F2 (archive changed since parking)"
echo "2026-12-03 22:14:00 PARKED $UT/data/$F2 -> $UT/hdd/$F2 (0123456789abcdef)" >> $UT/leads/results/hddpark.log
run INKUNPARK_FLOOR_GIB=1; state
echo "=== 5 symlink to a foreign target is refused"
rm -f $UT/data/$F3; head -c 1000 /dev/urandom > $UT/foreign.bin; ln -s $UT/foreign.bin $UT/data/$F3
run INKUNPARK_FLOOR_GIB=1 INKUNPARK_FILES=$F3; state
echo "=== 6 resume from a half part file + rsync failure keeps the link"
rm -f $UT/data/$F3; ln -s $UT/hdd/$F3 $UT/data/$F3; head -c 3000000 $UT/hdd/$F3 > $UT/data/$F3.unpark.part
run INKUNPARK_FLOOR_GIB=1 INKUNPARK_FILES=$F3; state
echo "=== 7 missing HDD file"
rm -f $UT/data/$F3; ln -s $UT/hdd/$F3 $UT/data/$F3; mv $UT/hdd/$F3 $UT/hdd/$F3.gone
run INKUNPARK_FLOOR_GIB=1 INKUNPARK_FILES=$F3; state
echo "=== done; hdd files intact:"; ls -l $UT/hdd | cut -c1-120
echo "=== log"; cat $UT/leads/results/inkunpark.log | cut -c1-200 | tail -40
