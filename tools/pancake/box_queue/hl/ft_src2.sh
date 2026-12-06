#!/bin/sh
# READ-ONLY extracts of the engine serve-request key parser -> $D/hl/ftcp/src_reqkeys.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$D/dev27wt
O=$D/hl/ftcp
F=$W/engine/src/program/generate.cpp
{
echo "=== key == lines"
grep -n 'key == "' "$F" | cut -c1-210 | head -120
echo "=== serve protocol keys (terminal/serve)"
ls "$W/terminal/serve" | head -80
} > "$O/src_reqkeys.txt" 2>&1
sed -n '20940,21010p' "$F" | cut -c1-260 > "$O/src_reqkeys_ctx.txt"
sed -n '165,185p' "$W/engine/include/strata/core/arch_defaults.hpp" | cut -c1-400 > "$O/src_lazy.txt"
sed -n '1,60p' "$W/engine/src/core/conversation_disk_env.def" | cut -c1-300 > "$O/src_envdef_head.txt"
grep -c 'STRATA_ENV(' "$W/engine/src/core/conversation_disk_env.def" > "$O/src_envdef_n.txt"
grep -o 'STRATA_ENV("[A-Z0-9_]*", [A-Za-z]*' "$W/engine/src/core/conversation_disk_env.def" | awk -F', ' '{print $2}' | sort | uniq -c > "$O/src_envdef_classes.txt"
