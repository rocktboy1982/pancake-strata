#!/bin/sh
# dm_h2h.sh (stage dmdh2h / dmdh2h102): the head-to-head with OUR DENSE KERNEL FINALLY LINKED, GPU alone, no model.  NOT RUN (PC session 2026-12-03).  Replaces the pfg block of hl_h2h.sh.
# WHY hlh2h printed pfg=0 (MEASURED, box files read read-only): results hl/h2h/pfg-compile-core-10.0.log says
#   "fatal error: '.../p24wt/engine/include/platform/hip_compat/cuda_runtime.h' file not found"
# i.e. hl_h2h.sh named include/platform/hip_compat; the tree has engine/include/strata/platform/hip_compat.  The compile failed, the script printed "dense kernel arm: compile FAILED ... building
# without it" and built the harness without the arm, so best_lt_vs_pfg=0.000 for every shape.  Two more things would have failed after that one and are handled here:
#   * wmma_gemm.cu references three symbols that live elsewhere in the engine (strata::kernels::hip_unsloth::*): hl_h2h_pfg_stubs.cpp defines them (no: false) so the link works without the engine
#   * the harness source must be the one with the new contenders (pfg:*, wmma:*, --dispatch-out): it is taken from the dm-disp worktree $D/dmdwt (made by stage dmdmake), not from $D/hl
# Needs: stage dmdmake done (results/dmdmake-strata.rc = 0; the worktree $D/dmdwt exists with terminal/tools/hip/hl_h2h.cpp).
# Parameters (environment): DM_ROCM (default /opt/rocm/core-10.2) selects the toolchain AND the runtime; stage dmdh2h102 uses the default, dmdh2h100 sets DM_ROCM=/opt/rocm/core-10.0.
#   DM_MARGIN (default 3): --margin-pct of the dispatch table.    DM_MODE=compile: only build, do not run (the compile check of the stage).
# Runs: A  the production shapes (default case list: 15 shape families x T 8192 / 32768 + bf16 4096 x 320 x 10240): every library algorithm (--all, ws cap 32 MiB), hipblasGemmEx, our dense kernels
#          (f16: pfg:kernel_bk64 + wmma:generic_f16 + the instantiated STRATA_PF_* variants; bf16: pfg:bk64_bf16 + wmma:generic_bf16); writes the dispatch table pf-dispatch-<arch>-<version>.txt (rows 'dtype N K ldy T library|dense ...')
#       B  the same cases again (--reps 7) as the repeat: the two tables are compared by dm_h2h_cmp.py in the report line; a row whose choice differs between A and B is NOT stable (inside the 3.7% run-to-run spread of T-2095)
# ESTIMATE (not measured): A 6-12 min per ROCm version (hlh2h of 2026-12-03 took 18 min for A + B32 + B256 + C (rocBLAS sweep) + D; A is the cheap part), B the same: 12-24 min per version.
# Output: results/dmd/h2h-<ver>-{A,B}.{txt,csv}, results/dmd/pf-dispatch-<ver>-{A,B}.txt, summary; last line DMH2H_DONE rc=N
D=/home/dan/clone-of-d/pancake-box/leads-test; RES=$D/results/dmd; WT=$D/dmdwt; ENG=$WT/engine; HL=$WT/terminal/tools/hip
ROC=${DM_ROCM:-/opt/rocm/core-10.2}; VER=$(basename "$ROC"); MARGIN=${DM_MARGIN:-3}; MODE=${DM_MODE:-}
mkdir -p "$RES" "$D/tmp" "$D/dmd/h2h"
OBJ=$D/dmd/h2h
finish() { echo "DMH2H_DONE rc=$1"; echo "$1" > "$RES/dmdh2h-$VER.rc"; exit "$1"; }
[ "$(cat $D/results/dmdmake-strata.rc 2>/dev/null)" = 0 ] || { echo "ERROR: dmdmake did not build (results/dmdmake-strata.rc is not 0)"; finish 2; }
[ -f $HL/hl_h2h.cpp ] && [ -f $HL/hl_h2h_pfg_stubs.cpp ] || { echo "ERROR: no $HL/hl_h2h.cpp or hl_h2h_pfg_stubs.cpp (stage dmdmake makes $WT)"; finish 2; }
[ -f $ENG/src/prefill/wmma_gemm.cu ] && [ -f $ENG/src/prefill/pf_dispatch.hpp ] || { echo "ERROR: no wmma_gemm.cu / pf_dispatch.hpp under $ENG/src/prefill"; finish 2; }
[ -d $ENG/include/strata/platform/hip_compat ] || { echo "ERROR: no $ENG/include/strata/platform/hip_compat (the path hlh2h got wrong)"; finish 2; }
[ -x $ROC/bin/hipcc ] || { echo "ERROR: no $ROC/bin/hipcc"; finish 2; }
export PATH=$ROC/bin:$PATH LD_LIBRARY_PATH=$ROC/lib ROCM_PATH=$ROC HIP_PATH=$ROC HIP_VISIBLE_DEVICES=0 TMPDIR=$D/tmp
EXE=$OBJ/dm_h2h-$VER
COMPAT=$ENG/include/strata/platform/hip_compat
# 1. the engine's WMMA file, compiled exactly as the engine's CMake does (hip_compat first on the include path, STRATA_USE_HIP, STRATA_WMMA_GFX11 from the build's architecture list)
"$ROC/bin/hipcc" -O3 --offload-arch=gfx1100 -std=c++20 -I$COMPAT -I$ENG/include -I$ENG/src/prefill -include $COMPAT/cuda_runtime.h -DSTRATA_USE_HIP -DSTRATA_WMMA_GFX11 -c $ENG/src/prefill/wmma_gemm.cu -o $OBJ/wmma_gemm-$VER.o > $OBJ/pfg-compile-$VER.log 2>&1 || { echo "ERROR: wmma_gemm.cu did not compile: $(tail -5 $OBJ/pfg-compile-$VER.log | tr '\n' ' ' | cut -c1-500)"; finish 2; }
# 2. the three symbols it needs from the engine
"$ROC/bin/hipcc" -O3 --offload-arch=gfx1100 -std=c++17 -I$ENG/include -c $HL/hl_h2h_pfg_stubs.cpp -o $OBJ/stubs-$VER.o > $OBJ/stubs-compile-$VER.log 2>&1 || { echo "ERROR: stubs did not compile: $(tail -5 $OBJ/stubs-compile-$VER.log | tr '\n' ' ' | cut -c1-500)"; finish 2; }
# 3. the harness with the dense arm; the engine's pf_dispatch.hpp (header only) gives it the table format and the decision rule
"$ROC/bin/hipcc" -O3 --offload-arch=gfx1100 -std=c++17 -DH2H_WITH_PFG -DSTRATA_USE_HIP -DSTRATA_WMMA_GFX11 -I$ENG/include -I$ENG/src/prefill -o $EXE $HL/hl_h2h.cpp $OBJ/wmma_gemm-$VER.o $OBJ/stubs-$VER.o -lhipblas -lhipblaslt -lrocblas > $OBJ/compile-$VER.log 2>&1 || { echo "ERROR: compile/link failed: $(grep -E 'error|undefined' $OBJ/compile-$VER.log | head -5 | tr '\n' ' ' | cut -c1-600)"; finish 2; }
echo "dense kernel arm: compiled and linked ($EXE)"
[ "$MODE" = compile ] && finish 0
if pgrep -f "[a]btest.py|[s]trata --serve|[q]uality_gate.py|[t]ask_gate.py|[t]une_hipblaslt|[r]ocprof|[s]erve/server.py" >/dev/null 2>&1; then echo "ERROR: the box is busy"; finish 3; fi
# the arm must really be in the binary: the meta line says pfg=1 (hlh2h printed pfg=0 and nobody looked)
timeout -k 30 120 $EXE --only f16,8192,10240,2560,10240 --reps 1 --iters 3 --warm-ms 200 > $RES/dmdh2h-$VER-smoke.txt 2>&1
grep -q "pfg=1" $RES/dmdh2h-$VER-smoke.txt || { echo "ERROR: the smoke run says pfg=0 (the dense arm is not in the binary): $(head -3 $RES/dmdh2h-$VER-smoke.txt | tr '\n' ' ' | cut -c1-300)"; finish 2; }
grep -q "pfg:kernel_bk64" $RES/dmdh2h-$VER-smoke.txt || grep -q "DENSE dtype=f16" $RES/dmdh2h-$VER-smoke.txt || { echo "ERROR: the smoke run has no DENSE line"; finish 2; }
rc=0
echo "== A $(date '+%T')"
timeout -k 30 2400 $EXE --all --pfg-variants --margin-pct $MARGIN --csv $RES/h2h-$VER-A.csv --dispatch-out $RES/pf-dispatch-$VER-A.txt > $RES/h2h-$VER-A.txt 2>&1 || rc=1
echo "== B $(date '+%T')"
timeout -k 30 2400 $EXE --all --pfg-variants --reps 7 --margin-pct $MARGIN --csv $RES/h2h-$VER-B.csv --dispatch-out $RES/pf-dispatch-$VER-B.txt > $RES/h2h-$VER-B.txt 2>&1 || rc=1
grep -h "^DENSE " $RES/h2h-$VER-A.txt > $RES/h2h-$VER-summary-A.txt 2>&1
grep -h "^DENSE " $RES/h2h-$VER-B.txt > $RES/h2h-$VER-summary-B.txt 2>&1
# per-shape verdict agreement between A and B (rows are 'dtype N K ldy T choice ...': the key is the first five fields)
if [ -s $RES/pf-dispatch-$VER-A.txt ] && [ -s $RES/pf-dispatch-$VER-B.txt ]; then
  awk '!/^#/ && NF>=6 && $1!~/^STRATA/ {print $1" "$2" "$3" "$4" "$5" "$6}' $RES/pf-dispatch-$VER-A.txt | sort > $RES/dm-choice-A-$VER.tmp
  awk '!/^#/ && NF>=6 && $1!~/^STRATA/ {print $1" "$2" "$3" "$4" "$5" "$6}' $RES/pf-dispatch-$VER-B.txt | sort > $RES/dm-choice-B-$VER.tmp
  echo "rows A=$(wc -l < $RES/dm-choice-A-$VER.tmp) B=$(wc -l < $RES/dm-choice-B-$VER.tmp) agree=$(comm -12 $RES/dm-choice-A-$VER.tmp $RES/dm-choice-B-$VER.tmp | wc -l) dense_A=$(grep -c ' dense$' $RES/dm-choice-A-$VER.tmp) dense_B=$(grep -c ' dense$' $RES/dm-choice-B-$VER.tmp)"
fi
echo "dispatch tables: $RES/pf-dispatch-$VER-A.txt (use A; B is the repeat)"
finish $rc
