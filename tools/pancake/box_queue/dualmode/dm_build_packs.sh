#!/bin/sh
# dm_build_packs.sh SPECSCRIPT : runs a build script written by layer_sens.py arms (hybrid_pack.py calls).  Sourced by dm_sens.sh / dm_hyb.sh.  NOT RUN.
# Disk ledger: every hybrid pack is native_experts.txt (3 KB) + symlinks; NO expert bytes are copied.  New directories under $DATA/packs/<tag> and $DATA/models/<tag> only (hybrid_pack.py
# refuses to overwrite a different build and leaves an identical one alone).
# usage (after dm_common.sh): build_packs SCRIPT.sh   -> rc 0 when no FAILED line
build_packs() {
  before=$(free_gb)
  DM_PY="$ABTEST_PYTHON" sh "$1" > "$R/dmbuild.$$.txt" 2>&1
  cat "$R/dmbuild.$$.txt" | grep -E "^(BUILT|EXISTS|ERROR|FAILED|hybrid:)" | head -80
  after=$(free_gb)
  echo "DISK LEDGER: free before ${before} GB, after ${after} GB (expected unchanged: links only)"
  ! grep -q -E "^(ERROR|FAILED)" "$R/dmbuild.$$.txt"
}
