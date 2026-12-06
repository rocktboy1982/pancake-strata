#!/bin/sh
# rocm10_remove.sh: remove ROCm 10.0 (the 33 installed amdrocm*10.0* packages, 7.4 GB) from the box.  Owner order 2026-12-06.
#   sh rocm10_remove.sh                DRY RUN (default): computes the package list, prints the exact `sudo -n apt -s remove` plan and the alternatives that
#                                      will change, runs every refusal check; changes nothing (apt -s is a simulation)
#   sh rocm10_remove.sh --apply        refuses unless every check passes, saves the list to $D/hl/rocm10_removed.txt BEFORE removing, runs
#                                      `sudo -n apt remove -y <exactly the list>`, then verifies and prints a one-line RESULT
#   sh rocm10_remove.sh --undo         DRY RUN of the reinstall: prints `sudo -n apt install -y name=version ...` from the saved list
#   sh rocm10_remove.sh --undo --apply runs it (needs the AMD repo https://stable.repo.amd.com/rocm/core/packages/ubuntu2604 stable/main reachable)
# REFUSES (exit 1): a stage is running (last START/END/FAIL event of $D/run.log is START) or run.log cannot be read; any process maps a file under
# /opt/rocm/core-10.0 (scan of /proc/*/maps; maps of other users' processes are unreadable without root and are counted, see the line); the package list
# is not the 33-package shape (count 33, every name matches amdrocm*10.0*, every version 10.0.0-4, status ii) or the apt simulation would remove
# or install anything outside the list.  Needs the sudoers grant for /usr/bin/apt only (no update-alternatives, no mv: nothing here uses them as root).
# Run it in an idle gap between stages (see README-rocm10.txt: the gap-catcher).  Environment (hooks for the stub tests, leave unset on the box):
#   D (default /home/dan/clone-of-d/pancake-box/leads-test)  ROCM_BASE (/opt/rocm)  PROC_DIR (/proc)  ROCM10_EXPECT_N (33)  ROCM10_EXPECT_VER (10.0.0-4)
#   ROCM10_HIP_PREFIX (7.17: the libamdhip64 version the 10.2 tree must show)
D=${D:-/home/dan/clone-of-d/pancake-box/leads-test}
B=${ROCM_BASE:-/opt/rocm}
P=${PROC_DIR:-/proc}
EXN=${ROCM10_EXPECT_N:-33}
EXV=${ROCM10_EXPECT_VER:-10.0.0-4}
HIPV=${ROCM10_HIP_PREFIX:-7.17}
OUT=$D/hl/rocm10_removed.txt
APPLY=0; UNDO=0
for a in "$@"; do case $a in --apply) APPLY=1;; --undo) UNDO=1;; *) echo "usage: rocm10_remove.sh [--apply] [--undo] [--undo --apply]"; exit 2;; esac; done
die() { echo "RESULT REFUSED $*"; exit 1; }
fail() { echo "RESULT FAIL $*"; exit 1; }

if [ $UNDO = 1 ]; then
  [ -f "$OUT" ] || fail "no saved list $OUT (nothing to reinstall from)"
  spec=$(grep -v '^#' "$OUT" | awk 'NF>=2 {printf "%s=%s ", $1, $2}')
  [ -n "$spec" ] || fail "saved list $OUT is empty"
  echo "REINSTALL: sudo -n apt install -y $spec"
  echo "NOTE needs the AMD repo reachable (https://stable.repo.amd.com/rocm/core/packages/ubuntu2604 stable/main); no cached debs exist (MEASURED 2026-12-06)."
  echo "NOTE reinstall re-registers the alternatives (priority 1000000000 against 1403264230 of 10.2): auto mode keeps 10.2 as the default; the manual choice of 10.0 is NOT restored (UNVERIFIED, needs update-alternatives as root)."
  if [ $APPLY = 1 ]; then
    sudo -n apt install -y $spec; rc=$?
    [ $rc = 0 ] && echo "RESULT UNDO-APPLIED reinstall rc=0" || fail "reinstall rc=$rc"
    exit $rc
  fi
  echo "RESULT UNDO-DRYRUN (add --apply to run the reinstall)"; exit 0
fi

# ---- 1. the package list, computed now
raw=$(dpkg-query -W -f='${Package} ${Version} ${db:Status-Abbrev}\n' 'amdrocm*10.0*' 2>/dev/null | awk '$3 ~ /^i/ {print $1, $2, $3}' | sort)
[ -n "$raw" ] || { echo "RESULT NOTHING no installed amdrocm*10.0* package (already removed?)"; exit 0; }
n=$(printf '%s\n' "$raw" | wc -l)
printf '%s\n' "$raw" | while read -r name ver st; do
  case $name in amdrocm*10.0*) :;; *) echo "BADNAME $name"; exit 1;; esac
  [ "$ver" = "$EXV" ] || { echo "BADVER $name $ver"; exit 1; }
  [ "$st" = ii ] || { echo "BADSTATUS $name $st"; exit 1; }
done > /tmp/.rocm10_shape.$$ 2>&1 || true
if [ -s /tmp/.rocm10_shape.$$ ]; then cat /tmp/.rocm10_shape.$$; rm -f /tmp/.rocm10_shape.$$; die "package list has a name/version/status outside the 10.0 shape"; fi
rm -f /tmp/.rocm10_shape.$$
[ "$n" = "$EXN" ] || die "package list has $n packages, the shape is $EXN (MEASURED 2026-12-06): stop and look"
pk=$(printf '%s\n' "$raw" | awk '{printf "%s ", $1}')
echo "PACKAGES ($n):"; printf '%s\n' "$raw" | awk '{printf "  %s %s\n", $1, $2}'

# ---- 2. what apt would do (simulation; nothing changes)
sim=$(sudo -n apt -s remove $pk 2>&1); rc=$?
echo "PLAN: sudo -n apt -s remove <the $n packages>  (rc=$rc)"
printf '%s\n' "$sim" | grep -E '^(Remv|Inst|Purg|Conf)' | cut -c1-110 | head -n 60
printf '%s\n' "$sim" | grep -E 'to remove|newly installed|upgraded' | head -n 3
[ $rc = 0 ] || die "apt -s remove failed rc=$rc (sudo grant, or a dependency problem): $(printf '%s\n' "$sim" | tail -n 2 | tr '\n' ' ' | cut -c1-160)"
stray=$(printf '%s\n' "$sim" | grep -E '^(Remv|Purg) ' | awk '{print $2}' | while read -r x; do case " $pk" in *" $x "*) :;; *) echo "$x";; esac; done)
[ -z "$stray" ] || die "the plan removes packages outside the list: $(echo $stray | cut -c1-200)"
inst=$(printf '%s\n' "$sim" | grep -c -E '^Inst ')
[ "$inst" = 0 ] || die "the plan installs/upgrades $inst packages"

# ---- 3. the alternatives that will change (read only: update-alternatives --query needs no root)
echo "ALTERNATIVES now (the prerm of amdrocm-core10.0-gfx1100 runs update-alternatives --remove for each; man: a link that points at the removed path goes to another alternative and the group returns to AUTO mode):"
chg=0
for a in rocm-lib rocm-bin core core-10 rocm-include rocm-llvm rocm-amdgcn rocm-libexec rocm-share; do
  q=$(update-alternatives --query $a 2>/dev/null)
  [ -n "$q" ] || { echo "  $a: not registered"; continue; }
  v=$(printf '%s\n' "$q" | sed -n 's/^Value: //p'); m=$(printf '%s\n' "$q" | sed -n 's/^Status: //p'); bst=$(printf '%s\n' "$q" | sed -n 's/^Best: //p')
  case $v in *core-10.0*) c="CHANGES -> $bst (mode $m -> auto)"; chg=$((chg+1));; *) c="unchanged";; esac
  echo "  $a: value $v, mode $m, best $bst: $c"
done
echo "  ($chg alternative groups point at core-10.0 now)"

# ---- 4. refusals: stage running, process mapping the tree
chk_state() {
  [ -r "$D/run.log" ] || return 2
  last=$(grep -E ' (START|END|FAIL) ' "$D/run.log" | tail -n 1)
  case "$last" in *" START "*) echo "$last"; return 1;; esac
  return 0
}
chk_maps() {
  hits=; unread=0
  for m in "$P"/[0-9]*/maps; do
    [ -e "$m" ] || continue
    if [ -r "$m" ]; then grep -q "$B/core-10\.0" "$m" 2>/dev/null && hits="$hits ${m#$P/}"; else unread=$((unread+1)); fi
  done
  MAPS_UNREAD=$unread
  [ -z "$hits" ] || { echo "pids mapping $B/core-10.0:$hits"; return 1; }
  return 0
}
s=$(chk_state); sr=$?
[ $sr = 2 ] && die "cannot read $D/run.log: the state of the queue is unknown"
[ $sr = 1 ] && die "a stage is running (last run.log event: $s)"
mp=$(chk_maps); mr=$?
[ $mr = 0 ] || die "$mp"
echo "CHECKS ok: run.log last event is not START; no readable process maps $B/core-10.0 ($MAPS_UNREAD maps unreadable: other users)"

if [ $APPLY = 0 ]; then
  echo "RESULT DRYRUN ok packages=$n alternatives_changing=$chg refusals=none (add --apply in an idle gap)"
  exit 0
fi

# ---- 5. apply: save the list FIRST, re-check the gap, remove, verify
[ -e "$OUT" ] && die "$OUT exists (an earlier removal record is never overwritten: move it away on purpose)"
mkdir -p "$D/hl" 2>/dev/null
{ echo "# rocm10_removed.txt: packages removed by rocm10_remove.sh $(date +%F_%T); reinstall: sudo -n apt install -y name=version ..."; printf '%s\n' "$raw" | awk '{print $1, $2}'; } > "$OUT" || fail "cannot write $OUT"
echo "SAVED $OUT ($n packages)"
s=$(chk_state); [ $? = 0 ] || { rm -f "$OUT"; die "a stage started meanwhile: $s"; }
mp=$(chk_maps); [ $? = 0 ] || { rm -f "$OUT"; die "$mp"; }
echo "RUN: sudo -n apt remove -y <the $n packages>"
sudo -n apt remove -y $pk > "$D/hl/rocm10_remove.apt.log" 2>&1; rc=$?
tail -n 4 "$D/hl/rocm10_remove.apt.log" | cut -c1-160
[ $rc = 0 ] || fail "apt remove rc=$rc (log $D/hl/rocm10_remove.apt.log; saved list $OUT; undo: sh rocm10_remove.sh --undo --apply)"

# ---- 6. verify
bad=
for l in lib bin core core-10 include llvm amdgcn libexec; do
  t=$(readlink -f "$B/$l" 2>/dev/null)
  case $t in *core-10.2*) echo "  $B/$l -> $t";; *) echo "  $B/$l -> ${t:-(dangling)}  <-- NOT core-10.2"; bad="$bad $l";; esac
done
hip=$(readlink -f "$B/core-10.2/lib/libamdhip64.so" 2>/dev/null); hv=${hip##*libamdhip64.so.}
case $hv in $HIPV*) echo "  libamdhip64 version $hv";; *) echo "  libamdhip64 version '${hv:-none}' <-- expected $HIPV.x"; bad="$bad hipver";; esac
if [ -x "$B/bin/hipconfig" ]; then echo "  hipconfig: $("$B/bin/hipconfig" --version 2>/dev/null | head -n 1)"; fi
if [ -e "$B/core-10.0" ]; then echo "  $B/core-10.0 still exists: $(ls -A "$B/core-10.0" 2>/dev/null | head -n 5 | tr '\n' ' ')"; bad="$bad core-10.0-left"; else echo "  $B/core-10.0 is gone"; fi
left=$(dpkg-query -W -f='${Package} ${db:Status-Abbrev}\n' 'amdrocm*10.0*' 2>/dev/null | awk '$2 ~ /^i/' | wc -l)
[ "$left" = 0 ] || bad="$bad pkgs-left=$left"
if [ -z "$bad" ]; then echo "RESULT OK removed=$n default=core-10.2 hip=$hv core-10.0=gone saved=$OUT"; exit 0; fi
echo "RESULT PROBLEM removed=$n problems:$bad (saved list $OUT; undo: sh rocm10_remove.sh --undo --apply; a dangling alternative needs root update-alternatives: coordinator)"
exit 1
