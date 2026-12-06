#!/bin/sh
# READ/COPY ONLY. Copies tool files + listings into $D/hl/ftcp for scp. Runs no tests.
D=/home/dan/clone-of-d/pancake-box/leads-test
O=$D/hl/ftcp
mkdir -p "$O"
W=$D/dev27wt
ls -l "$W/tools/pancake" > "$O/ls_tools.txt" 2>&1
ls "$W/bench/specs" > "$O/ls_specs.txt" 2>&1
ls -l "$D/pf" > "$O/ls_pf.txt" 2>&1
ls -l "$D/trn" "$D/wbg" "$D/gp" "$D/ft" > "$O/ls_trn_wbg_gp_ft.txt" 2>&1
cp "$W/tools/pancake/abtest.py" "$O/abtest.py.cur"
cp "$W/tools/pancake/os_tune.sh" "$O/os_tune.sh.cur" 2>/dev/null
for f in "$D"/pf/*.py "$D"/pf/*.sh; do [ -f "$f" ] && cp "$f" "$O/pf_$(basename "$f")"; done
for f in "$D"/trn/*.py "$D"/trn/*.sh "$D"/wbg/*.py "$D"/wbg/*.sh "$D"/gp/*.py "$D"/gp/*.sh "$D"/ft/*.py "$D"/ft/*.sh; do [ -f "$f" ] && cp "$f" "$O/$(basename "$(dirname "$f")")_$(basename "$f")"; done
# engine switch reads
grep -rn 'getenv' "$W/src" 2>/dev/null | wc -l > "$O/getenv_count.txt"
grep -rln 'getenv' "$W/src" 2>/dev/null | head -80 > "$O/getenv_files.txt"
find "$W" -maxdepth 3 -name 'env*.def' -o -maxdepth 3 -name 'env*.h' 2>/dev/null | grep -v build | head > "$O/envdef_files.txt"
(cd "$W" && git log --oneline | head -3) > "$O/gitlog.txt" 2>&1
(cd "$W" && git rev-parse --abbrev-ref HEAD) >> "$O/gitlog.txt" 2>&1
tar cf "$O/specs_dev27.tar" -C "$W/bench" specs 2>/dev/null
ls "$D/tfa/specs" > "$O/ls_tfa_specs.txt" 2>&1
ls -l "$D"/*.json 2>/dev/null | wc -l > "$O/n_rootjson.txt"
