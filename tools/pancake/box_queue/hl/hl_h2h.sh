#!/bin/sh
# hl_h2h.sh (stage hlh2h): T10 head-to-head microbenchmark, GPU alone, no model.  NOT RUN (PC session 2026-12-03).  Needs $D/hl/{hl_h2h.cpp,hl_cases_thin.txt,hl_cases_rb.txt}.
# H2H_ROCM (default /opt/rocm/core-10.0) selects the toolchain AND runtime; run the stage twice with H2H_ROCM=/opt/rocm/core-10.2 for the 10.2 table (stage hlh2h102).
# H2H_MODE=names: only --dump-names (solution / kernel name census of the build, ~1 min; stages hlnames100 / hlnames102).
# Runs: A default production shapes, --all at the 32 MiB workspace cap (library solution census + best vs rocBLAS default vs our dense kernel if it links);
#       B thin shapes (T8) at --ws-mib 32 and 256 with --all (do solutions that need workspace exist, and do they win?);
#       C rocBLAS solution sweep on the T=8192 subset (--iters 5 --reps 3);
#       D one shape with TENSILE_SOLUTION_SELECTION_METHOD=2 (plan unknown U6; informational).
# ESTIMATE (not measured): A 8-20 min, B 5-10 min, C 5-25 min; 20-55 min total.  Output: results/hl/h2h-<ver>-*.txt|csv, last line HLH2H_DONE rc=N.
D=/home/dan/clone-of-d/pancake-box/leads-test; HL=$D/hl; RES=$D/results/hl
ROC=${H2H_ROCM:-/opt/rocm/core-10.0}; VER=$(basename "$ROC")
mkdir -p "$RES" "$D/tmp" "$HL/h2h"
finish() { echo "HLH2H_DONE rc=$1"; echo "$1" > "$RES/hlh2h-$VER.rc"; exit "$1"; }
[ -f $HL/hl_h2h.cpp ] || { echo "ERROR: $HL/hl_h2h.cpp missing"; finish 2; }
[ -x $ROC/bin/hipcc ] || { echo "ERROR: no $ROC/bin/hipcc"; finish 2; }
export PATH=$ROC/bin:$PATH LD_LIBRARY_PATH=$ROC/lib ROCM_PATH=$ROC HIP_VISIBLE_DEVICES=0 TMPDIR=$D/tmp
EXE=$HL/h2h/hl_h2h-$VER
LIBS="-lhipblas -lhipblaslt -lrocblas"
PFG=""
if [ "${H2H_PFG:-1}" = 1 ] && [ -f $D/p24wt/engine/src/prefill/wmma_gemm.cu ]; then
  ENG=$D/p24wt/engine
  if "$ROC/bin/hipcc" -O3 --offload-arch=gfx1100 -std=c++20 -I$ENG/include/platform/hip_compat -I$ENG/include -I$ENG/src/prefill -include $ENG/include/platform/hip_compat/cuda_runtime.h -DSTRATA_USE_HIP -DSTRATA_WMMA_GFX11 -c $ENG/src/prefill/wmma_gemm.cu -o $HL/h2h/wmma_gemm-$VER.o > $HL/h2h/pfg-compile-$VER.log 2>&1; then PFG="-DH2H_WITH_PFG $HL/h2h/wmma_gemm-$VER.o"; echo "dense kernel arm: compiled"; else echo "dense kernel arm: compile FAILED (see $HL/h2h/pfg-compile-$VER.log); building without it"; fi
fi
"$ROC/bin/hipcc" -O3 --offload-arch=gfx1100 -std=c++17 $PFG -o $EXE $HL/hl_h2h.cpp $LIBS > $HL/h2h/compile-$VER.log 2>&1 || { echo "ERROR: compile failed: $(tail -5 $HL/h2h/compile-$VER.log | tr '\n' ' ' | cut -c1-500)"; finish 2; }
if [ "$H2H_MODE" = names ]; then
  timeout -k 30 300 $EXE --dump-names $RES/names-$VER.txt > $RES/names-$VER.stdout 2>&1; rc=$?; echo "names: $(grep -c . $RES/names-$VER.txt 2>/dev/null) lines (bf16 + f16 solutions of $VER)"; finish $rc
fi
if pgrep -f "[a]btest.py|[s]trata --serve|[q]uality_gate.py|[t]ask_gate.py|[t]une_hipblaslt|[r]ocprof" >/dev/null 2>&1; then echo "ERROR: the box is busy"; finish 3; fi
rc=0
echo "== A $(date '+%T')"; timeout -k 30 1800 $EXE --all --csv $RES/h2h-$VER-A.csv > $RES/h2h-$VER-A.txt 2>&1 || rc=1
echo "== B32 $(date '+%T')"; timeout -k 30 1200 $EXE --all --ws-mib 32 --cases $HL/hl_cases_thin.txt --csv $RES/h2h-$VER-B32.csv > $RES/h2h-$VER-B32.txt 2>&1 || rc=1
echo "== B256 $(date '+%T')"; timeout -k 30 1200 $EXE --all --ws-mib 256 --cases $HL/hl_cases_thin.txt --csv $RES/h2h-$VER-B256.csv > $RES/h2h-$VER-B256.txt 2>&1 || rc=1
echo "== C $(date '+%T')"; timeout -k 30 2400 $EXE --rocblas-sweep --iters 5 --reps 3 --warm-ms 800 --cases $HL/hl_cases_rb.txt --csv $RES/h2h-$VER-C.csv > $RES/h2h-$VER-C.txt 2>&1 || rc=1
echo "== D (probe U6: Origami / Stream-K selection env on one shape, does the candidate count change?) $(date '+%T')"
TENSILE_SOLUTION_SELECTION_METHOD=2 timeout -k 30 600 $EXE --all --only bf16,8192,10240,2560,10240 --csv $RES/h2h-$VER-D.csv > $RES/h2h-$VER-D.txt 2>&1 || echo "(D nonzero exit: informational)"
grep -h "^RESULT\|^case " $RES/h2h-$VER-A.txt $RES/h2h-$VER-B256.txt > $RES/h2h-$VER-summary.txt 2>&1
finish $rc
