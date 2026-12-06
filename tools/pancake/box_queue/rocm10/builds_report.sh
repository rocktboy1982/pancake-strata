#!/bin/sh
# builds_report.sh: READ-ONLY report of every build-* directory in $D: size, last use, whether it is a 10.2 build (name ends -102), whether its binary
# carries a ROCm 10.0 reference (RUNPATH/RPATH via readelf, ldd resolution with no LD_LIBRARY_PATH, the string core-10.0 inside the binary) and which
# stage lines in $D/stages.txt (pending and finished: every line) name the directory.  Changes nothing.  The coordinator decides with the owner what to
# archive or delete (10.0-era builds are rebuilt from source on 10.2: nothing here deletes).
#   sh builds_report.sh            one tab-separated line per build + a summary
# Environment: D (default /home/dan/clone-of-d/pancake-box/leads-test), STAGES (default $D/stages.txt), BIN (binary name inside a build dir; default strata).
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
STAGES=${STAGES:-$D/stages.txt}
BIN=${BIN:-strata}
cd "$D" || { echo "RESULT FAIL no such directory $D"; exit 2; }
printf 'build\tsize_mib\tlast_use\tis_102\tbinary\trunpath_10.0\tldd_10.0\tstring_10.0\tstages_naming_it\n'
tot=0; n=0; old=0
for d in "$D"/build-*; do
  [ -d "$d" ] || continue
  b=${d##*/}
  kb=$(du -sk "$d" 2>/dev/null | cut -f1); [ -n "$kb" ] || kb=0
  mib=$((kb/1024)); tot=$((tot+kb)); n=$((n+1))
  # last use: newest of the directory itself and the binary (a build that ran leaves a newer log / binary access is not tracked: mtime only)
  lu=$(stat -c '%y' "$d" 2>/dev/null | cut -c1-16)
  if [ -f "$d/$BIN" ]; then bm=$(stat -c '%y' "$d/$BIN" 2>/dev/null | cut -c1-16); [ -n "$bm" ] && [ "$bm" \> "$lu" ] && lu=$bm; fi
  case $b in *-102) is=yes;; *) is=no;; esac
  rp=-; ld=-; st=-; bin=no
  if [ -f "$d/$BIN" ]; then
    bin=yes
    if command -v readelf >/dev/null 2>&1; then
      if readelf -d "$d/$BIN" 2>/dev/null | grep -E 'RPATH|RUNPATH' | grep -q 'core-10\.0'; then rp=YES; else rp=no; fi
    else rp=n/a; fi
    if command -v ldd >/dev/null 2>&1; then
      if env -u LD_LIBRARY_PATH ldd "$d/$BIN" 2>/dev/null | grep -q 'core-10\.0'; then ld=YES; else ld=no; fi
    else ld=n/a; fi
    if grep -a -q 'core-10\.0' "$d/$BIN" 2>/dev/null; then st=YES; else st=no; fi
  fi
  ns=0; [ -r "$STAGES" ] && ns=$(grep -v '^#' "$STAGES" | grep -c -F "$b")
  first=
  [ "$ns" != 0 ] && first=$(grep -v '^#' "$STAGES" | grep -F "$b" | cut -d'|' -f1 | head -n 5 | tr '\n' ',')
  [ "$is" = no ] && old=$((old+1))
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s %s\n' "$b" "$mib" "$lu" "$is" "$bin" "$rp" "$ld" "$st" "$ns" "$first"
done
echo "RESULT builds=$n total_mib=$((tot/1024)) non102=$old (read-only; nothing changed)"
