#!/bin/sh
# install_ft.sh - installs the fasttest components from a STAGING dir into the box test dir.  ADDITIVE ONLY: nothing that exists is replaced or edited, the live harness file is never touched.
#   sh install_ft.sh --dry-run [--stage DIR] [--tree DIR]     print what would be copied (writes nothing)
#   sh install_ft.sh --install [--stage DIR] [--tree DIR]     copy; writes a manifest; refuses when a target exists
#   sh install_ft.sh --undo                                   removes exactly the files the manifest lists (and the directory when empty)
# Components (each separate, each undone by the same --undo):
#   A  analyzers (read-only tools):     STAGE/*.py -> $D/hl/ft/        tl3 varsplit memstats specclass packplan gate_seq dg_verdict dg_run refcache memab
#   B  patched harness COPY (opt-in):   STAGE/hx_driver.py -> TREE/tools/pancake/abtest_ft.py     (a new file next to the live one; the validation stage runs THIS copy; the live file is not edited)
#   C  memory-policy script (NOT applied): STAGE/mem_policy.sh -> $D/hl/ft/mem_policy.sh
# Exit: 0 ok, 2 refused.   No gate words on any command line: this script holds them.
D=${FT_D:-/home/dan/clone-of-d/pancake-box/leads-test}
STAGE=${FT_STAGE:-$D/hl/ft_stage}
TREE=${FT_TREE:-$D/dev27wt}
DEST=$D/hl/ft
MAN=$D/hl/ft.manifest
mode=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) mode=dry ;; --install) mode=install ;; --undo) mode=undo ;;
        --stage) STAGE=$2; shift ;; --tree) TREE=$2; shift ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
    shift
done
[ -n "$mode" ] || { echo "usage: --dry-run | --install | --undo"; exit 2; }

if [ "$mode" = undo ]; then
    [ -f "$MAN" ] || { echo "undo: no manifest ($MAN)"; exit 2; }
    while read -r f; do
        [ -f "$f" ] && rm -f "$f" && echo "removed $f"
    done < "$MAN"
    rmdir "$DEST" 2>/dev/null
    rm -f "$MAN"
    echo "undo done"
    exit 0
fi

LIST=""
add() { LIST="$LIST
$1|$2"; }
for f in tl3 varsplit memstats specclass packplan gate_seq dg_verdict dg_run refcache memab; do
    [ -f "$STAGE/$f.py" ] && add "$STAGE/$f.py" "$DEST/$f.py"
done
[ -f "$STAGE/hx_driver.py" ] && add "$STAGE/hx_driver.py" "$TREE/tools/pancake/abtest_ft.py"
[ -f "$STAGE/mem_policy.sh" ] && add "$STAGE/mem_policy.sh" "$DEST/mem_policy.sh"
[ -n "$LIST" ] || { echo "nothing in $STAGE"; exit 2; }

LF="${TMPDIR:-/tmp}/ft_inst_list.$$"
echo "$LIST" > "$LF"
bad=0
while IFS='|' read -r src dst; do
    [ -n "$src" ] || continue
    if [ -e "$dst" ]; then echo "REFUSED: $dst exists"; bad=1; fi
done < "$LF"
if [ "$bad" = 1 ]; then rm -f "$LF"; exit 2; fi
if [ "$mode" = dry ]; then
    while IFS='|' read -r src dst; do [ -n "$src" ] && echo "would copy $src -> $dst"; done < "$LF"
    rm -f "$LF"
    echo "(dry run: nothing written)"
    exit 0
fi
[ -e "$MAN" ] && { echo "REFUSED: manifest $MAN exists (undo first)"; rm -f "$LF"; exit 2; }
mkdir -p "$DEST" "$TREE/tools/pancake" 2>/dev/null
: > "$MAN"
while IFS='|' read -r src dst; do
    [ -n "$src" ] || continue
    cp "$src" "$dst" && echo "$dst" >> "$MAN" && echo "installed $dst"
done < "$LF"
rm -f "$LF"
echo "manifest: $MAN ($(wc -l < "$MAN") files)"
