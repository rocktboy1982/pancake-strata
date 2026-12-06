#!/bin/sh
# bs_store_test.sh: unit tests of bs_store.py on stubs (POSIX sh / dash).  Writes only under a temp dir.  rc 0 = all ok.
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-python3}
T=$(mktemp -d /tmp/bst.XXXXXX); trap 'rm -rf "$T"' EXIT
export BS_STATE_DIR=$T/state; mkdir -p "$BS_STATE_DIR"
R=$T/root; B="$PY $HERE/bs_store.py"
FAIL=0
t() { # t NAME EXPECTED_RC cmd...
  n=$1; want=$2; shift 2
  out=$("$@" 2>&1); rc=$?
  if [ "$rc" = "$want" ]; then echo "ok   $n"; else echo "FAIL $n: rc=$rc want $want: $out"; FAIL=1; fi
  LAST=$out
}
has() { case "$LAST" in *"$1"*) echo "ok   output has: $1";; *) echo "FAIL output lacks '$1': $LAST"; FAIL=1;; esac; }
printf 'stub exe' > $T/exe; mkdir -p $T/build-x-102; cp $T/exe $T/build-x-102/exe1
printf 'RD_HEADER x\nruntime=/opt/rocm/core-10.2  hipblaslt_lib=x\n' > $T/rd102.txt
printf 'RD_HEADER x\nruntime=/opt/rocm/core-10.0  hipblaslt_lib=x\n' > $T/rd100.txt
C="$B put --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long64k --metric prefill_tps --stage st1"
t put-10.2-clean 0 $C --values 641.0,640.8 --clean yes --rd-binary $T/rd102.txt;  has stored
t put-10.0-rejected 3 $C --values 641.0 --clean yes --rd-binary $T/rd100.txt;      has R1
t put-no-header-rejected 3 $C --values 641.0 --clean yes;                          has R1
t put-unclean-rejected 3 $C --values 588.1 --clean no --runtime /opt/rocm/core-10.2; has R2
t put-qwen4-nonfinite 3 $B put --root $R --pack Qwen4-35B-A3B-IQ4_XS --exe $T/build-x-102/exe1 --case short --metric decode_tps --values 80 --stage q --clean yes --runtime /opt/rocm/core-10.2 --nonfinite 1; has R3
t put-iq2xs-decode-before-ftval1 3 $B put --root $R --pack IQ2_XS --exe $T/build-x-102/exe1 --case short --metric decode_tps --values 50 --stage q --clean yes --runtime /opt/rocm/core-10.2; has R4
t put-longdec-rejected 3 $B put --root $R --pack Qwen3.6 --exe $T/build-x-102/exe1 --case longdec32k --metric decode_tps --values 45 --stage q --clean yes --runtime /opt/rocm/core-10.2; has R5
t put-twice-adds 0 $C --values 641.2 --clean yes --rd-binary $T/rd102.txt;         has "n=3"
t check-trusted 0 $B check --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long64k --metric prefill_tps --canary 640.9; has TRUSTED
t check-retry 12 $B check --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long64k --metric prefill_tps --canary 588.1; has RETRY
t check-retry-ok 0 $B check --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long64k --metric prefill_tps --canary 588.1 --retry 641.0; has "dirty start"
t check-drift 10 $B check --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long64k --metric prefill_tps --canary 588.1 --retry 590; has DRIFT
t check-nobaseline 11 $B check --root $R --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --case long32k --metric prefill_tps --canary 1000; has NO-BASELINE
# put-from-jsonl: 2 clean starts, 1 unclean, 1 discarded, 1 other arm
cat > $T/s.jsonl <<'J'
{"arm":"base","clean":true,"rows":[{"case":"short","decode_tps":114.0},{"case":"short","decode_tps":114.2},{"case":"long64k","prompt_tps":500.0},{"case":"long64k","prompt_tps":641.0},{"case":"longdec32k","decode_tps":45.0}]}
{"arm":"base","clean":true,"rows":[{"case":"short","decode_tps":110.0},{"case":"short","decode_tps":114.0},{"case":"long64k","prompt_tps":640.8}]}
{"arm":"base","clean":false,"rows":[{"case":"short","decode_tps":50.0},{"case":"short","decode_tps":50.0}]}
{"arm":"base","clean":true,"regime":{"discarded":true},"rows":[{"case":"short","decode_tps":60.0}]}
{"arm":"other","clean":true,"rows":[{"case":"short","decode_tps":999.0}]}
J
t pfj 0 $B put-from-jsonl $T/s.jsonl --root $R --arm base --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --exe $T/build-x-102/exe1 --stage fj --rd-binary $T/rd102.txt; has "2 clean"; has "REJECT longdec32k"; has "[114.2, 114.0]"
t pfj-rt10.0 0 $B put-from-jsonl $T/s.jsonl --root $R --arm base --pack Qwen3.6 --exe $T/build-x-102/exe1 --stage fj --rd-binary $T/rd100.txt; has "REJECT short"
t list 0 $B list --root $R; has "short"
# seed: stub inventory, matching and mismatching sha256, never overwrite
H="pack,build,stage,arm,arm_kind,case,metric,valid102,date_last,bin_sha256,median_good"
{ echo "stage,pack,build,exe_sha1,bin_sha256,tree_head,runtime,valid102,date_first,date_last,arm,arm_kind,case,metric,n_starts,n_good,n_slow_or_disc,median_good,mean_good,min_good,max_good,cv_pct_good,median_all"
  echo "ft-q36-d1,Qwen3.6-35B-A3B-UD-Q4_K_XL,build-dev27-102,,338c6a326efc,x,/opt/rocm/core-10.2,1,d,2026-12-06 09:00,base,base,short,decode_tps,1,1,0,113.95,0,0,0,,0"
  echo "ft-q36-p1,Qwen3.6-35B-A3B-UD-Q4_K_XL,build-dev27-102,,338c6a326efc,x,/opt/rocm/core-10.2,1,d,2026-12-06 10:00,base,base,short,decode_tps,1,1,0,114.1,0,0,0,,0"
  echo "pf27fa,Qwen3.6-35B-A3B-UD-Q4_K_XL,build-pf27-102,,c6e564b471fa,x,/opt/rocm/core-10.2,1,d,2026-12-06 10:00,base-late,late,short,decode_tps,1,1,0,118.7,0,0,0,,0"
  echo "pf27tim,Qwen3.6-35B-A3B-UD-Q4_K_XL,build-pf27-102,,c6e564b471fa,x,/opt/rocm/core-10.2,1,d,2026-12-06 10:00,base-late,late,long64k,prefill_tps,1,1,0,641.4,0,0,0,,0"
  echo "old,Qwen3.6-35B-A3B-UD-Q4_K_XL,build-dev27-102,,338c6a326efc,x,/opt/rocm/core-10.0,0,d,2026-12-01 10:00,base,base,short,decode_tps,1,1,0,70,0,0,0,,0"
  echo "o,Ornith-1.5-35B-Q4_K_M,build-dev27-102,,aaaaaaaaaaaa,x,/opt/rocm/core-10.2,1,d,2026-12-06 10:00,orn-def,base,short,decode_tps,1,1,0,146,0,0,0,,0"; } > $T/inv.csv
SD="--exe-sha1 build-dev27-102=c542b2 --exe-sha1 build-pf27-102=bcdfd9 --bin-sha256 build-dev27-102=338c6a326efc70 --bin-sha256 build-pf27-102=c6e564b471fa68"
t seed 0 $B seed --root $T/seedroot --inventory $T/inv.csv $SD; has "[113.95, 114.1]"; has "does not match the box binary"; has "2 stored"
t seed-again 0 $B seed --root $T/seedroot --inventory $T/inv.csv $SD; has "0 stored, 2 existed"
t seed-check-short 0 $B check --root $T/seedroot --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --build build-dev27-102 --exe-sha1 c542b2 --case short --metric decode_tps --canary 114.2; has TRUSTED
t seed-check-n1 13 $B check --root $T/seedroot --pack Qwen3.6-35B-A3B-UD-Q4_K_XL --build build-pf27-102 --exe-sha1 bcdfd9 --case long64k --metric prefill_tps --canary 641.4; has NOT-ELIGIBLE
t selftest 0 $B selftest; has "selftest ok"
[ $FAIL = 0 ] && echo "BS_STORE_TEST ok" || echo "BS_STORE_TEST FAILED"
exit $FAIL
