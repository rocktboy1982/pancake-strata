#!/bin/sh
# hipflags-probe.v1.sh - LEADS.md Part T T8: which candidate compiler flags does THIS box's HIP compiler accept, and does each one CHANGE the code?
# (box job; compile only, no engine, no GPU use.)  One device-only compile of one real HIP unit per candidate, to assembly, gfx1100, the unit's own
# defines; the instruction text and the kernel-descriptor lines are compared with the default compile.  Verdict per candidate:
#   CHANGES  accepted and the code differs from the default (the flag does something on this unit; insns and v_dual counts are printed)
#   SAME     accepted but the code is identical (a no-op on this unit, or an unknown VALUE that clang 24 ignores without a diagnostic: -mllvm
#            -amdgpu-sched-strategy=<unknown value> is silently ignored, so "it compiled" proves nothing, only CHANGES does)
#   WARN     accepted with a diagnostic (unused argument, unknown ...): no effect
#   REJECT   the compiler stopped (unknown option name, needs another mode)
# Measured on the PC on 2026-12-10 (ROCm 10.2 SDK, AMD clang 24.0.0git, unit src/prefill/moe_f16_kq.cu, insns 30,663 / v_dual 1,054 by default):
#   vopd=false CHANGES (29,810 / 0), vopd=true SAME, sched-strategy=max-ilp CHANGES (29,132 / 1,575), =max-memory-clause CHANGES (31,383 / 978),
#   -mcumode CHANGES (30,597 / 1,054; descriptor workgroup_processor_mode 0 in 8 kernels), a bogus strategy value SAME, --offload-compress WARN (unused argument).
# (-mllvm --amdgpu-unroll-threshold-local=600 and -foffload-lto: see the printed verdict; -foffload-lto needs -fgpu-rdc and is not a candidate here.)
# Repeatability: with the same flags two compiles are byte-identical only with a fixed -cuid (the default draws a new CUID per run): the unit is compiled with -cuid=hipflags.
# Writes only into $HF_OUT (default a mktemp dir under /mnt/pancake/hipflags).  More candidates: HF_CANDIDATES="flag1|tok flag2" (one group per word, | joins tokens).
#   HF_SRC=<engine tree> (default /mnt/pancake/hipflags/src)   HF_UNIT=<unit relative to HF_SRC> (default src/prefill/moe_f16_kq.cu; absent -> a small built-in kernel)
ROCM=${ROCM:-/opt/rocm/core-10.2}; CXX=${CXX:-$ROCM/lib/llvm/bin/clang++}; HF_ROOT=${HF_ROOT:-/mnt/pancake/hipflags}
HF_SRC=${HF_SRC:-$HF_ROOT/src}; HF_UNIT=${HF_UNIT:-src/prefill/moe_f16_kq.cu}
[ -x "$CXX" ] || { echo "ERROR no compiler at $CXX"; exit 2; }
mkdir -p "$HF_ROOT" 2>/dev/null
OUT=${HF_OUT:-$(mktemp -d "$HF_ROOT/probe.XXXXXX")} || { echo "ERROR no scratch dir"; exit 2; }
if pgrep -f "[n]inja|[a]btest.py|[s]trata --serve|[s]erve/server.py|[q]uality_gate.py|[t]ask_gate.py|[r]eplay_turns.py|[c]test" >/dev/null 2>&1; then echo "ERROR the box is busy: not starting"; exit 2; fi
if [ -f "$HF_SRC/$HF_UNIT" ]; then
  UNIT=$HF_SRC/$HF_UNIT
  DEFS="-std=c++20 -DNDEBUG -DGGML_USE_HIP=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_VERIFY_MAX_T=16 -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I$HF_SRC/include/strata/hip_compat -I$HF_SRC/third_party/ggml -I$HF_SRC/include"
else
  UNIT=$OUT/empty.hip; DEFS=""
  printf '#include <hip/hip_runtime.h>\n__global__ void k(float* p){ p[threadIdx.x] = (float)threadIdx.x; }\n' > "$UNIT"
  echo "NOTE no $HF_SRC/$HF_UNIT: the built-in kernel is too small for the scheduler flags to show (SAME is expected); use a real unit"
fi
"$CXX" --version | head -2
one() { # one <tag> <flags...>: compile to assembly, print nothing; result in $OUT/<tag>.s and $OUT/<tag>.txt
  tag=$1; shift
  "$CXX" -x hip --offload-arch=gfx1100 --offload-device-only -S -O3 -cuid=hipflags $DEFS "$@" -o "$OUT/$tag.s" "$UNIT" > "$OUT/$tag.txt" 2>&1
}
norm() { grep -E '^[[:space:]]+(v_|s_|global_|buffer_|ds_|flat_|scratch_|\.amdhsa_)' "$1" | sed 's/;.*//'; }
one default || { echo "ERROR the default compile of $UNIT failed: $(tail -3 "$OUT/default.txt")"; exit 2; }
norm "$OUT/default.s" > "$OUT/default.n"; DSUM=$(sha256sum < "$OUT/default.n" | cut -d' ' -f1)
echo "DEFAULT insns=$(grep -c -E '^[[:space:]]+(v_|s_|global_|buffer_|ds_|flat_|scratch_)' "$OUT/default.n") v_dual=$(grep -c v_dual "$OUT/default.n") unit=$UNIT"
DEF="-mllvm|-amdgpu-enable-vopd=false -mllvm|-amdgpu-enable-vopd=true -mllvm|-amdgpu-sched-strategy=max-ilp -mllvm|-amdgpu-sched-strategy=max-memory-clause -mcumode -mno-cumode -mllvm|--amdgpu-unroll-threshold-local=600 --offload-compress"
n=0
for c in ${HF_CANDIDATES:-$DEF}; do
  n=$((n+1)); flags=$(echo "$c" | tr '|' ' ')
  if one "c$n" $flags; then
    norm "$OUT/c$n.s" > "$OUT/c$n.n"
    insns=$(grep -c -E '^[[:space:]]+(v_|s_|global_|buffer_|ds_|flat_|scratch_)' "$OUT/c$n.n"); dual=$(grep -c v_dual "$OUT/c$n.n")
    if grep -qiE "unused-command-line|unknown argument|unknown option|ignor(ed|ing)|not supported|unsupported" "$OUT/c$n.txt"; then
      echo "WARN    $flags :: $(grep -iE 'unused-command-line|unknown argument|unknown option|ignor(ed|ing)|not supported|unsupported' "$OUT/c$n.txt" | head -1)"
    elif [ "$(sha256sum < "$OUT/c$n.n" | cut -d' ' -f1)" = "$DSUM" ]; then echo "SAME    $flags (insns=$insns v_dual=$dual)"
    else echo "CHANGES $flags (insns=$insns v_dual=$dual)"; fi
  else
    echo "REJECT  $flags :: $(grep -iE 'error|unknown|unsupported' "$OUT/c$n.txt" | head -1)"
  fi
done
echo "HIPFLAGS_PROBE_DONE (files in $OUT)"
