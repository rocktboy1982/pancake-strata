# The ROCm root, one rule for every runner (owner 2026-12-06).  SOURCE it (POSIX sh, dash ok):  . "$(dirname "$0")/../rocm_root.sh"
# (from tools/pancake/box_chains; from tools/pancake itself: . "$(dirname "$0")/rocm_root.sh").  Sets and exports STRATA_ROCM_ROOT:
#   1. STRATA_ROCM_ROOT when set and not empty (a trailing slash is dropped);
#   2. else the highest installed ${STRATA_ROCM_BASE:-/opt/rocm}/core-X.Y[.Z], version-sorted by number (core-10.10 > core-10.2);
#      plain core / core-10 (alternatives links) never count;
#   3. else the base itself when it is a directory; else the base.
# A root that is not a directory or has no lib/libamdhip64.so* prints ONE line on stderr and exits 3 (the sourcing script stops).
# Same rule in python: tools/pancake/rocm_root.py.  STRATA_ROCM_BASE is a host-test hook.
_rr_base=${STRATA_ROCM_BASE:-/opt/rocm}; _rr_base=${_rr_base%/}
_rr_root=${STRATA_ROCM_ROOT:-}; _rr_root=${_rr_root%/}
if [ -z "$_rr_root" ]; then
  _rr_best=$(for _rr_d in "$_rr_base"/core-[0-9]*.[0-9]*; do
      [ -d "$_rr_d" ] || continue
      _rr_n=${_rr_d##*/core-}
      case $_rr_n in *[!0-9.]*|.*|*.|*..*) continue ;; esac
      printf '%s %s\n' "$(printf '%s' "$_rr_n" | awk -F. '{printf "%06d%06d%06d%06d", $1, $2, ($3==""?0:$3), ($4==""?0:$4)}')" "$_rr_d"
    done | sort | tail -n 1 | cut -d' ' -f2-)
  if [ -n "$_rr_best" ]; then _rr_root=$_rr_best; elif [ -d "$_rr_base" ]; then _rr_root=$_rr_base; else _rr_root=$_rr_base; fi
fi
if [ ! -d "$_rr_root" ]; then
  echo "ROCM_ROOT $_rr_root does not exist (set STRATA_ROCM_ROOT to an installed ROCm tree)" >&2; exit 3
fi
_rr_ok=
for _rr_f in "$_rr_root"/lib/libamdhip64.so*; do [ -e "$_rr_f" ] && _rr_ok=1; done
if [ -z "$_rr_ok" ]; then
  echo "ROCM_ROOT $_rr_root has no lib/libamdhip64.so (not a ROCm tree; set STRATA_ROCM_ROOT)" >&2; exit 3
fi
STRATA_ROCM_ROOT=$_rr_root; export STRATA_ROCM_ROOT
unset _rr_base _rr_root _rr_best _rr_d _rr_n _rr_ok _rr_f
