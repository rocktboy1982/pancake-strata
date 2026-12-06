#!/bin/sh
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/probe_ink_b.out
RK=/opt/rocm/core-10.0
{
echo "== rocm layout"; ls -l /opt/rocm/ | head; readlink -f $RK; readlink -f $RK/lib/libamdhip64.so
export LD_LIBRARY_PATH=$RK/lib PATH=$RK/bin:$PATH
echo "== ldd stock"; ldd $D/bin/stock-inkling.bin | cut -c1-160
echo "== version"; timeout 20 $D/bin/stock-inkling.bin --version 2>&1 | head -3
echo "== git bundle in a scratch repo"
T=$D/tmp/inkprobe_git; rm -rf $T; mkdir -p $T; git -C $T init -q && echo init-ok
git -C $T bundle verify $D/inkling/all/ink-all-full.bundle; echo verify-rc=$?
git -C $T bundle list-heads $D/inkling/all/ink-all-full.bundle | grep -q "refs/heads/ink-all\$" && echo head-ok
git -C $T fetch -q -f $D/inkling/all/ink-all-full.bundle ink-all:refs/heads/inkall; echo fetch-rc=$?
git -C $T rev-parse inkall
for x in engine/src/inkling2/hip/ink_hip_combo.h engine/src/inkling2/hip/ink_hip_cap.h engine/src/inkling2/hip/ink_hip_decfuse.hip.h engine/src/inkling2/hip/ink_hip_port1.h engine/tests/core/ink_hip_cap_test.cpp engine/tests/core/ink_hip_combo_test.cpp terminal/serve/server.py bench/corpus/src terminal/tools/inkling_tokenizer.py; do git -C $T cat-file -e inkall:$x && echo "path ok $x" || echo "path MISSING $x"; done
for n in ink_hip_port1_test ink_hip_cap_test ink_hip_combo_test ink_hip_promote_policy_test; do printf '%s ' $n; git -C $T show inkall:engine/CMakeLists.txt | grep -c "add_executable($n "; done
rm -rf $T
echo "== p24wt vs inkwt front end"; ls -ld $D/p24wt/terminal/serve/server.py $D/p24wt/bench/corpus/src
echo "== mounts"; mount | grep -E "hdd1|clone-of-d" | cut -c1-160; ls -ld /mnt/hdd1/archive-pancake/inkling2-mini; ls -l /mnt/hdd1/archive-pancake/inkling2-mini/
echo "== hddpark log tail"; tail -12 $D/results/hddpark.log | cut -c1-200
echo "== mem"; free -g | head -2
} > $O 2>&1
