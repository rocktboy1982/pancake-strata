#!/bin/sh
# seed.sh [--dry-run]: seed results/baselines from the inventory, Qwen3.6 + Ornith default arms only; the exe hashes are READ from the binaries (sha256 prefix must match the inventory)
D=/home/dan/clone-of-d/pancake-box/leads-test
cd $D || exit 1
A=""
for b in build-dev27-102 build-pf27-102; do
  e=$D/$b/strata   # binary name
  A="$A --exe-sha1 $b=$(sha1sum $e | cut -d' ' -f1) --bin-sha256 $b=$(sha256sum $e | cut -d' ' -f1)"
done
python3 hl/ft/bs_store.py seed --inventory hl/d1r/usable_baselines.csv $A "$@"
