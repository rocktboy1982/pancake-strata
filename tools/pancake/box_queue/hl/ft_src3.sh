#!/bin/sh
# READ-ONLY: how the serve layer forwards per-request keys -> $D/hl/ftcp/src_server_keys.txt
D=/home/dan/clone-of-d/pancake-box/leads-test
W=$D/dev27wt
O=$D/hl/ftcp/src_server_keys.txt
{
echo "=== sampling_keys / strata_tune in terminal/serve"
grep -rn -e 'sampling_keys' -e 'strata_tune' -e 'strata\.mode' -e 'ecap_request' "$W/terminal/serve" 2>/dev/null | grep -v '/tests/' | cut -c1-240 | head -60
echo "=== request_mode.py head"
sed -n 1,60p "$W/terminal/serve/request_mode.py" | cut -c1-240
echo "=== env STRATA_ names of per-request equivalents"
grep -n -e 'STRATA_SPEC_MIN_P' -e 'STRATA_PCIE_FRAC' -e 'STRATA_PREFILL_PIPE' -e 'STRATA_AUX_CPUS' "$W/engine/src/program/generate.cpp" 2>/dev/null | cut -c1-200 | head -20
} > "$O" 2>&1
