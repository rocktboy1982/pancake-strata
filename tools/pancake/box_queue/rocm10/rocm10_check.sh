#!/bin/sh
# rocm10_check.sh: READ-ONLY before/after check for the ROCm 10.0 removal.  Changes nothing, runs nothing on the GPU.
#   sh rocm10_check.sh            prints sections and one RESULT line (exit 0 = nothing points at 10.0, 1 = something does)
# Sections: (1) the alternatives targets of /opt/rocm/{lib,bin,core,core-10,include,llvm,amdgcn,libexec,share} and their mode; (2) the installed
# amdrocm packages by version (10.0 / 10.2 counts); (3) processes that map /opt/rocm/core-10.0 (/proc/*/maps; unreadable ones counted);
# (4) files that still name core-10.0 (comment-only lines and the 10.2 env family env-*-102.sh / env-hl102*.sh do not count) outside the archive envs-old-10.0 and outside historical results: $D/env-*.sh, $D/*.sh, $D/hl/*.sh,
# and tools/pancake of every worktree $D/*wt (only .sh .py .json; a worktree on an old branch is expected to hit until it is updated to the dev
# that carries rocm_root.py; a hit in a file of a worktree that is NOT used by a pending stage is harmless).
# Environment: D (default /home/dan/clone-of-d/pancake-box/leads-test), ROCM_BASE (/opt/rocm), PROC_DIR (/proc).
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
B=${ROCM_BASE:-/opt/rocm}
P=${PROC_DIR:-/proc}
bad=0
echo "== 1 alternatives"
for l in lib bin core core-10 include llvm amdgcn libexec share; do
  t=$(readlink -f "$B/$l" 2>/dev/null)
  case $t in *core-10.0*) f="  <-- POINTS AT 10.0"; bad=$((bad+1));; *core-10.2*) f="";; *) f="  <-- not 10.2 (${t:-dangling})";; esac
  echo "  $B/$l -> ${t:-(missing)}$f"
done
for a in rocm-lib rocm-bin core core-10 rocm-include rocm-llvm rocm-amdgcn rocm-libexec rocm-share; do
  q=$(update-alternatives --query $a 2>/dev/null) || continue
  echo "  alt $a: mode $(printf '%s\n' "$q" | sed -n 's/^Status: //p') value $(printf '%s\n' "$q" | sed -n 's/^Value: //p') best $(printf '%s\n' "$q" | sed -n 's/^Best: //p')"
done
for c in hipcc hipconfig rocminfo; do
  w=$(command -v $c 2>/dev/null); [ -n "$w" ] && echo "  command $c -> $(readlink -f "$w")"
done
echo "== 2 packages"
dpkg-query -W -f='${Package} ${Version} ${db:Status-Abbrev}\n' 'amdrocm*' 2>/dev/null | awk '$3 ~ /^i/ {print $2}' | sort | uniq -c | sed 's/^/  versions: /'
n100=$(dpkg-query -W -f='${Package} ${db:Status-Abbrev}\n' 'amdrocm*10.0*' 2>/dev/null | awk '$2 ~ /^i/' | wc -l)
echo "  installed amdrocm*10.0* packages: $n100"
[ -d "$B/core-10.0" ] && { echo "  $B/core-10.0 exists"; [ "$n100" = 0 ] && echo "  (leftover directory with no package)"; }
echo "== 3 processes mapping $B/core-10.0"
hits=; unread=0
for m in "$P"/[0-9]*/maps; do
  [ -e "$m" ] || continue
  if [ -r "$m" ]; then grep -q "$B/core-10\.0" "$m" 2>/dev/null && hits="$hits ${m#$P/}"; else unread=$((unread+1)); fi
done
echo "  pids:${hits:- none} (unreadable maps: $unread)"
[ -z "$hits" ] || bad=$((bad+1))
echo "== 4 files naming core-10.0 (outside envs-old-10.0 and results)"
files=$(ls "$D"/env-*.sh "$D"/*.sh "$D"/hl/*.sh 2>/dev/null)
tot=0
for f in $files; do
  case ${f##*/} in env-*-102.sh|env-hl102*.sh) continue;; esac   # the 10.2 family: may name 10.0 in a note (same rule as envs_archive.sh)
  c=$(grep -v '^[[:space:]]*#' "$f" 2>/dev/null | grep -c 'core-10\.0'); [ "${c:-0}" -gt 0 ] && { echo "  $f: $c"; tot=$((tot+c)); }
done
for w in "$D"/*wt; do
  [ -d "$w/tools/pancake" ] || continue
  c=$(timeout 60 grep -r -I -l --include='*.sh' --include='*.py' --include='*.json' 'core-10\.0' "$w/tools/pancake" 2>/dev/null | grep -v -e '/verify_fixtures/' -e '/test_' | wc -l)
  [ "$c" -gt 0 ] && { echo "  worktree ${w##*/}: $c files in tools/pancake (old branch or not yet updated)"; }
done
echo "  loose files in $D: $tot lines"
[ "$tot" = 0 ] || bad=$((bad+1))
[ $bad = 0 ] && echo "RESULT CLEAN nothing points at ROCm 10.0 (alternatives, packages=$n100, maps, loose files)" || echo "RESULT HITS $bad section(s) still name or point at 10.0 (read the sections above; before the removal this is expected)"
[ $bad = 0 ]
