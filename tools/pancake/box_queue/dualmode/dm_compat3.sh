#!/bin/sh
# dm_compat3.sh (stage dmcompat3): is the IQ3_S pack's expert channel basis the Q2_0 pack's?  (q20r2compat2 measured it for the IQ2_XS pack's IQ2_S/IQ2_XXS/Q2_0 tensors only.)
# Read-only on both GGUF shards, CPU only, ~2-3 min ESTIMATE.  Reuses $D/q20build/q20r2_compat2.py and the venv of q20_gguf_venv.sh.  NOT RUN.
# Layers sampled: 0 (IQ3_XXS/IQ4_NL), 7 (IQ3_XXS/IQ4_NL), 1 (IQ2_S/Q2_0), 17 (IQ3_S/IQ4_NL), 21 (IQ3_S/Q2_0), 47 (IQ4_XS/IQ4_NL): every donor type of the IQ3_S pack (from its native_experts.txt).
# Output: results/dmcompat3.out (+ .rc).  PASS = median r >= 0.5 for gate/up/down and controls < 0.25 (the script's own rule); r >= 0.8 clearly shared.
. /home/dan/clone-of-d/pancake-box/leads-test/env-p24.sh || exit 1
. $D/dualmode/dm_common.sh || exit 1
mkdir -p "$R"
need_real dmcompat3 "$MQ20"; need_real dmcompat3 "$MIQ3"
sh $D/q20build/q20_gguf_venv.sh > "$R/dmcompat3.venv.txt" 2>&1 || fin dmcompat3 2 "venv step failed (see results/dmcompat3.venv.txt; the box may have no pip index)"
[ -f "$R/q20gguf-tools.txt" ] && [ -x "$D/tmp-gguf-venv/bin/python" ] || fin dmcompat3 2 "no venv python or q20gguf-tools.txt"
"$D/tmp-gguf-venv/bin/python" -B -I "$D/q20build/q20r2_compat2.py" --tools @"$R/q20gguf-tools.txt" --layers 0,7,1,17,21,47 --experts 0,17,255 "$MQ20" "$MIQ3" > "$R/dmcompat3.out" 2>&1
rc=$?
tail -12 "$R/dmcompat3.out"
fin dmcompat3 $rc "compat2 rc (0 PASS, 1 FAIL = a real finding, 2 input problem, 3 numpy Q2_0 decode disagrees)"
